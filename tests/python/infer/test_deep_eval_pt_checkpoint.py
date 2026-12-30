# SPDX-License-Identifier: LGPL-3.0-or-later
"""Restore training checkpoints for eager inference and export selected heads."""

import copy
import os
import tempfile
import unittest
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.evaluation.compare import (
    build_tester,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.neighbor.graph_builder import (
    resolve_graph_builder,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.checkpoint import (
    export_checkpoint,
)
from deepmd.infer import (
    DeepEval,
    DeepPot,
)
from deepmd.infer.graph.neighbors import (
    NeighborSearch,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)

from ...cases.seed import (
    GLOBAL_SEED,
)
from ...cases.training.checkpoints import (
    _build_graph_dpa1_model_and_params,
    _build_model_and_params,
    _save_multitask_checkpoint,
    _save_pt_checkpoint,
    _save_pt_checkpoint_compiled,
)


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (None, "Expected a model state dictionary"),
        ({}, r"missing '_extra_state\.model_params'"),
    ],
)
def test_invalid_checkpoint_rejected(
    tmp_path: Path, state: dict | None, message: str
) -> None:
    """Inference and export both require a model state and its definition."""
    checkpoint = tmp_path / "invalid.pt"
    torch.save({"model": state}, checkpoint)
    with pytest.raises(ValueError, match=message):
        DeepEval(checkpoint)
    with pytest.raises(ValueError, match=message):
        export_checkpoint(str(checkpoint), str(tmp_path / "invalid.pte"))


class TestTorchLoadPt(unittest.TestCase):
    """Predictions from a checkpoint match the source model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.model_params = _build_model_and_params()
        cls.pt_path = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
        _save_pt_checkpoint(cls.model, cls.model_params, cls.pt_path)
        cls.compiled = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
        cls.addClassCleanup(os.unlink, cls.compiled)
        _save_pt_checkpoint_compiled(cls.model, cls.model_params, cls.compiled)

    @classmethod
    def tearDownClass(cls) -> None:
        if os.path.exists(cls.pt_path):
            os.unlink(cls.pt_path)

    def test_metadata_accessors(self) -> None:
        de = InferenceSession(
            self.pt_path,
        )
        self.assertAlmostEqual(de.get_rcut(), self.model.get_rcut())
        self.assertEqual(de.get_type_map(), self.model.get_type_map())
        self.assertEqual(de.get_ntypes(), len(self.model.get_type_map()))
        self.assertEqual(de.get_dim_fparam(), 0)
        self.assertEqual(de.get_dim_aparam(), 0)
        self.assertEqual(de.metadata["lower_input_kind"], "graph")
        self.assertTrue(de.metadata["bounded_neighbors"])
        self.assertFalse(de.get_has_spin())

    def test_single_task_rejects_unknown_head(self) -> None:
        with self.assertRaisesRegex(ValueError, "Task 'missing' not found"):
            DeepPot(self.pt_path, head="missing")

    def test_nlist_controls_remain_available(self) -> None:
        InferenceSession(
            self.pt_path,
            neighbor_list=mock.sentinel.neighbor_list,
        )
        InferenceSession(
            self.pt_path,
            nlist_backend="native",
        )
        with self.assertRaisesRegex(ValueError, "only applies to full neighborhoods"):
            InferenceSession(
                self.pt_path,
                neighbor_graph_method="dense",
            )

    def test_eval_matches_source_model(self) -> None:
        """Load the checkpoint once and compare all sources with a direct forward."""
        with mock.patch("torch.load", wraps=torch.load) as read:
            dp = DeepEval(self.pt_path)
        read.assert_called_once()

        rng = np.random.default_rng(GLOBAL_SEED)
        natoms = 5
        nt = len(self.model.get_type_map())
        coords = rng.random((1, natoms, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([i % nt for i in range(natoms)], dtype=np.int32)

        coord_t = torch.tensor(
            coords, dtype=torch.float64, device=DEVICE
        ).requires_grad_(True)
        atype_t = torch.tensor(
            atom_types.reshape(1, -1), dtype=torch.int64, device=DEVICE
        )
        cell_t = torch.tensor(cells, dtype=torch.float64, device=DEVICE)
        ref = self.model.forward(coord_t, atype_t, cell_t, do_atomic_virial=True)

        record = serialize_model(self.model, self.model_params)
        fields = ("energy", "force", "virial", "atom_energy", "atom_virial")
        # A producer may resume training as soon as a session opens.
        source_model = copy.deepcopy(self.model)
        live = DeepEval(source_model)
        with torch.no_grad():
            source_model.atomic_model.out_bias.add_(1.0)
        for source, potential in (
            ("checkpoint", dp),
            ("compiled checkpoint", DeepPot(self.compiled)),
            ("module", live),
            ("record", DeepEval(record)),
        ):
            with self.subTest(source=source):
                self.assertIsInstance(potential, DeepPot)
                with mock.patch.object(
                    torch.autograd, "grad", wraps=torch.autograd.grad
                ) as grad:
                    total = potential.predict(
                        coords, cells, atom_types, output="energy"
                    )
                grad.assert_not_called()
                self.assertEqual(set(total), {"energy"})
                np.testing.assert_allclose(
                    total["energy"],
                    ref["energy"].detach().cpu().numpy(),
                    rtol=1e-10,
                    atol=1e-10,
                )
                outputs = potential.eval(coords, cells, atom_types, atomic=True)
                subset = potential.predict(
                    coords.copy(),
                    cells.copy(),
                    atom_types.copy(),
                    output=("virial", "energy"),
                )
                self.assertEqual(set(subset), {"energy", "virial"})
                for key in subset:
                    np.testing.assert_allclose(
                        subset[key],
                        ref[key].detach().cpu().numpy(),
                        rtol=1e-10,
                        atol=1e-10,
                    )
                for value, key in zip(outputs, fields, strict=True):
                    np.testing.assert_allclose(
                        value, ref[key].detach().cpu().numpy(), rtol=1e-10, atol=1e-10
                    )

    def test_unsupported_extension_raises(self) -> None:
        """Unsupported model suffixes produce an explicit error."""
        bogus = tempfile.NamedTemporaryFile(suffix=".pth", delete=False).name
        try:
            torch.save({"model": {}}, bogus)
            with self.assertRaisesRegex(ValueError, "Unsupported model file"):
                InferenceSession(bogus)
        finally:
            os.unlink(bogus)


class TestNeighborGraphMethodResolution(unittest.TestCase):
    """Auto graph-builder selection must cover each host policy explicitly."""

    def test_neighbor_strategy_uses_frame_count(self) -> None:
        """The search policy depends on device, frame count and available backends."""
        from deepmd.execution.neighbor import ranked as auto_neighbor_list

        vesin = auto_neighbor_list.VesinNeighborList
        nv = auto_neighbor_list.NvNeighborList
        cases = (
            ("auto", "cuda", 1, True, True, vesin),
            ("auto", "cuda", 4, True, True, nv),
            ("auto", "cuda", 1, True, False, nv),
            ("auto", "cuda", 4, False, True, vesin),
            ("auto", "cpu", 1, True, True, vesin),
            ("auto", "cpu", 4, True, True, nv),
            ("auto", "cuda", 1, False, False, None),
            ("auto", "cpu", 1, False, True, vesin),
            ("auto", "cpu", 1, True, False, nv),
            ("auto", "cpu", 1, False, False, None),
            ("native", "cuda", 1, True, True, None),
        )
        for method, device, nf, nv_available, vesin_available, expected in cases:
            with (
                self.subTest(method=method, device=device, nf=nf, expected=expected),
                mock.patch.object(
                    auto_neighbor_list, "is_nv_available", return_value=nv_available
                ),
                mock.patch.object(
                    auto_neighbor_list,
                    "is_vesin_torch_available",
                    return_value=vesin_available,
                ),
            ):
                coord = SimpleNamespace(device=torch.device(device))
                atype = np.zeros((nf, 2), dtype=np.int64)
                builder = auto_neighbor_list.make_neighbor_list(
                    method, coord.device, skin=1.0
                )
                if expected is None:
                    self.assertIsNone(builder)
                else:
                    self.assertIsInstance(builder.resolve(coord, atype), expected)

    def test_explicit_resolution(self) -> None:
        """Every implemented graph builder is accepted without rewriting."""
        with (
            mock.patch(
                "deepmd.execution.neighbor.nvalchemi.runtime.require_nv_available"
            ),
            mock.patch(
                "deepmd.execution.neighbor.cell_graph_builder.is_cell_search_available",
                return_value=True,
            ),
            mock.patch(
                "deepmd.execution.neighbor.vesin.search.is_vesin_torch_available",
                return_value=True,
            ),
        ):
            for method in ("dense", "ase", "cell", "vesin", "nv"):
                with self.subTest(method=method):
                    self.assertEqual(
                        resolve_graph_builder(method, torch.device("cpu")), method
                    )

    def test_auto_deferred_until_nf_known(self) -> None:
        """Construction-time resolve leaves ``auto`` unresolved without ``nf``."""
        self.assertEqual(
            resolve_graph_builder("auto", torch.device("cpu")),
            "auto",
        )


class TestCellGraphDeviceRouting(unittest.TestCase):
    """The CPU-only cell search must not receive CUDA tensors."""

    @staticmethod
    def _cell_search() -> NeighborSearch:
        with mock.patch(
            "deepmd.execution.neighbor.cell_graph_builder.is_cell_search_available",
            return_value=True,
        ):
            return NeighborSearch(
                {
                    "rcut": 3.0,
                    "bounded_neighbors": False,
                    "graph_edge_dtype": "float32",
                },
                torch.device("cuda"),
                ntypes=1,
                sort_neighbors=True,
                neighbor_list=None,
                nlist_backend="auto",
                neighbor_graph_method="cell",
                neighbor_skin=0.0,
            )

    def test_fused_cell_builder_uses_cpu(self) -> None:
        """The single-frame fused cell builder receives CPU inputs."""
        search = self._cell_search()
        expected = mock.sentinel.graph
        with mock.patch(
            "deepmd.execution.neighbor.cell_graph_builder.build_neighbor_graph_fused",
            return_value=expected,
        ) as builder:
            actual = search._build_eval_graph(
                np.zeros((1, 6)),
                np.zeros((1, 2), dtype=np.int64),
                np.eye(3).reshape(1, 9),
            )

        self.assertIs(actual, expected)
        for value in builder.call_args.args[:3]:
            self.assertEqual(value.device.type, "cpu")

    def test_general_cell_builder_uses_cpu(self) -> None:
        """The batched cell builder receives CPU inputs."""
        search = self._cell_search()
        expected = mock.sentinel.graph
        with mock.patch(
            "deepmd.execution.neighbor.cell_graph_builder.build_neighbor_graph_cell",
            return_value=expected,
        ) as builder:
            actual = search._build_eval_graph(
                np.zeros((2, 6)),
                np.zeros((2, 2), dtype=np.int64),
                np.tile(np.eye(3).reshape(1, 9), (2, 1)),
            )

        self.assertIs(actual, expected)
        for value in builder.call_args.args[:3]:
            self.assertEqual(value.device.type, "cpu")


@pytest.mark.parametrize("kind", ["dipole", "polar"])
def test_tensor_checkpoint_outputs(kind: str, tmp_path: Path) -> None:
    """The public tensor API preserves component and atom axes across frames."""
    params = {
        "type_map": ["H", "O"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [2, 1],
            "rcut": 3.0,
            "rcut_smth": 0.5,
            "neuron": [4, 8],
            "axis_neuron": 2,
            "seed": GLOBAL_SEED,
        },
        "fitting_net": {"type": kind, "neuron": [8, 8], "seed": GLOBAL_SEED},
    }
    model = get_model(copy.deepcopy(params)).to(DEVICE).eval()
    path = str(tmp_path / f"{kind}.pt")
    _save_pt_checkpoint(model, params, path)
    coords = np.random.default_rng(GLOBAL_SEED).uniform(0, 2, (2, 4, 3))
    types = np.array([[0, 0, 1, 0], [1, -1, 0, 0]], dtype=np.int64)
    reference = model(
        torch.as_tensor(coords, device=DEVICE),
        torch.as_tensor(types, device=DEVICE),
        do_atomic_virial=True,
    )
    dp = DeepEval(path, auto_batch_size=False, nlist_backend="native")
    for atomic, key in ((True, kind), (False, f"global_{kind}")):
        with mock.patch.object(
            torch.autograd, "grad", wraps=torch.autograd.grad
        ) as grad:
            prediction = dp.eval(coords, None, types, atomic=atomic, mixed_type=True)
        grad.assert_not_called()
        expected = reference[key].detach().cpu().numpy()
        if kind == "polar":
            expected = expected.reshape(*expected.shape[:-2], 9)
        np.testing.assert_allclose(prediction, expected, rtol=1e-10, atol=1e-10)

    if kind == "dipole":
        _, force, virial, _, atom_virial = dp.eval_full(
            coords, None, types, atomic=True, mixed_type=True
        )
        for value, key in ((force, "force"), (atom_virial, "atom_virial")):
            expected = reference[key].detach().cpu().numpy().swapaxes(1, 2)
            np.testing.assert_allclose(value, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(atom_virial.sum(2), virial, rtol=1e-10, atol=1e-10)
        shift = np.zeros_like(coords)
        shift[:, 0, 0] = 1e-5
        minus = dp.eval(coords - shift, None, types, atomic=False, mixed_type=True)
        plus = dp.eval(coords + shift, None, types, atomic=False, mixed_type=True)
        np.testing.assert_allclose(
            force[:, :, 0, 0], (minus - plus) / 2e-5, rtol=1e-7, atol=1e-8
        )


@pytest.mark.parametrize("preset", ["dpa4.5-nano", "dpa4c-mini"])
def test_property_checkpoint_graph(preset: str, tmp_path: Path) -> None:
    """The checkpoint preserves every neighbor and excludes padded atoms."""
    descriptor = {"use_amp": False, "seed": GLOBAL_SEED, "add_chg_spin_ebd": True}
    if preset == "dpa4.5-nano":
        descriptor.update(sel=4, random_gamma=False)
    params = expand_model_preset(
        {
            "preset": f"{preset}-v20261111",
            "type": "standard",
            "type_map": ["O", "H"],
            "descriptor": descriptor,
            "fitting_net": {
                "type": "property",
                "property_name": "gap",
                "task_dim": 2,
                "intensive": True,
                "seed": GLOBAL_SEED,
            },
        }
    )
    model = get_model(params).to(DEVICE).eval()
    model.atomic_model.out_bias[0, 1].fill_(0.5)
    path = str(tmp_path / "property.pt")
    _save_pt_checkpoint(model, params, path)
    coords = np.random.default_rng(GLOBAL_SEED).uniform(0, 3, (2, 8, 3))
    types = np.tile(np.arange(8) % 2, (2, 1))
    types[1, 2:] = -1
    states = np.array([[0.0, 1.0], [1.0, 2.0]])
    reference = model(
        torch.as_tensor(coords, device=DEVICE),
        torch.as_tensor(types, device=DEVICE),
        charge_spin=torch.as_tensor(states, device=DEVICE),
    )
    evaluator = DeepEval(path, auto_batch_size=False)
    assert evaluator.metadata["lower_input_kind"] == "graph"
    results = evaluator.eval(
        coords, None, types, mixed_type=True, atomic=True, charge_spin=states
    )
    for result, key in zip(results, ("gap", "atom_gap"), strict=True):
        np.testing.assert_allclose(
            result, reference[key].detach().cpu().numpy(), atol=2e-6, rtol=2e-5
        )


class TestTorchLoadPtGraphDPA1(unittest.TestCase):
    """Raw DPA1 checkpoints retain the source model's graph-forward semantics."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.model_params = _build_graph_dpa1_model_and_params()
        cls.pt_paths = {
            "plain": tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name,
            "compiled": tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name,
        }
        _save_pt_checkpoint(cls.model, cls.model_params, cls.pt_paths["plain"])
        _save_pt_checkpoint_compiled(
            cls.model,
            cls.model_params,
            cls.pt_paths["compiled"],
        )

    @classmethod
    def tearDownClass(cls) -> None:
        for path in cls.pt_paths.values():
            if os.path.exists(path):
                os.unlink(path)

    def test_zero_frames_and_empty_frames(self) -> None:
        """Inference requires a frame even when each frame contains no atoms."""
        path = self.pt_paths["plain"]
        types = np.array([0, 1, 0], dtype=np.int32)
        with DeepPot(path) as dp:
            for natoms in (3, 0):
                with (
                    self.subTest(natoms=natoms),
                    self.assertRaisesRegex(ValueError, "at least one frame"),
                ):
                    dp.eval(np.empty((0, natoms, 3)), None, types[:natoms])
            energy, force, virial = dp.eval(np.empty((2, 0, 3)), None, [])
            np.testing.assert_array_equal(energy, np.zeros((2, 1)))
            self.assertEqual(force.shape, (2, 0, 3))
            np.testing.assert_array_equal(virial, np.zeros((2, 9)))

        with DeepPot(path, auto_batch_size=False, neighbor_graph_method="dense") as dp:
            with self.assertRaisesRegex(ValueError, "at least one frame"):
                dp.session.eval(np.empty(0), None, types)

    def test_hessian_is_requested_per_call(self) -> None:
        """A padded batch differentiates each frame without changing later requests."""
        dp = DeepPot(self.pt_paths["compiled"])
        self.assertFalse(dp.has_hessian)
        self.assertTrue(dp.supports_hessian)
        coords = np.array(
            [
                [[0.0, 0.0, 0.0], [4.5, 7.5, 0.0], [1.0, 1.0, 0.0]],
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.5, 1.0, 0.0]],
            ]
        )
        types = np.array([[0, -1, 1], [0, 1, 1]])
        ordinary = dp.eval(coords, None, types, mixed_type=True)
        with torch.no_grad():
            *results, hessian = dp.eval(
                coords, None, types, mixed_type=True, hessian=True
            )
        self.assertEqual(hessian.shape, (2, 9, 9))
        np.testing.assert_array_equal(hessian[0, 3:6], 0)
        np.testing.assert_array_equal(hessian[0, :, 3:6], 0)
        np.testing.assert_allclose(hessian, hessian.swapaxes(1, 2), atol=1e-10)
        for actual, expected in zip(results, ordinary, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-10)
        delta = np.zeros_like(coords)
        delta[:, 0, 0] = 1e-5
        _, minus, _ = dp.eval(coords - delta, None, types, mixed_type=True)
        _, plus, _ = dp.eval(coords + delta, None, types, mixed_type=True)
        np.testing.assert_allclose(
            hessian[:, :, 0], (minus - plus).reshape(2, 9) / 2e-5, atol=1e-7
        )

    def test_dp_test_optional_hessian(self) -> None:
        """Test only selected labels and preserve the atom order on both axes."""
        dp = DeepPot(self.pt_paths["plain"])
        types = np.array([1, 0, 1])
        with tempfile.TemporaryDirectory() as directory:
            system = Path(directory)
            (system / "nopbc").touch()
            np.savetxt(system / "type.raw", types, fmt="%d")
            # Consecutive Hessians can have different force availability.
            # A second labeled run checks detail ordering across missing frames.
            offsets = [None, 1, 2, 3, None, 4, 5]
            for index, offset in enumerate(offsets):
                folder = system / f"set.{index:03d}"
                folder.mkdir()
                coords = np.array(
                    [[0.0, 0.0, 0.0, 1.0, 0.2 * index, 0.0, -0.4, 1.3, 0.1]]
                )
                np.save(folder / "coord.npy", coords)
                if offset is not None:
                    _, force, _, matrix = dp.eval(coords, None, types, hessian=True)
                    np.save(folder / "hessian.npy", matrix + offset)
                    if offset in (1, 3):
                        np.save(folder / "force.npy", force + offset)

            detail = system / "test.h.out"
            for budget in (81, 1_000_000):
                detail.write_text("stale\n")
                data = DeepmdData(directory, shuffle_test=False)
                with (
                    mock.patch.dict(os.environ, {"DP_TEST_CHUNK_ATOMS": str(budget)}),
                    mock.patch.object(dp, "predict", wraps=dp.predict) as evaluate,
                ):
                    tester = build_tester(dp, atomic=False)
                    errors = tester.run(
                        data, directory, len(offsets), str(system / "test")
                    )
                self.assertEqual(
                    [
                        "hessian" in call.kwargs["output"]
                        for call in evaluate.call_args_list
                        for _ in call.args[0]
                    ],
                    [offset is not None for offset in offsets],
                )
                np.testing.assert_allclose(errors["mae_f"], (2.0, 18))
                np.testing.assert_allclose(errors["rmse_f"], (np.sqrt(5), 18))
                np.testing.assert_allclose(errors["mae_h"], (3.0, 405))
                np.testing.assert_allclose(errors["rmse_h"], (np.sqrt(11), 405))
                reference, prediction = np.loadtxt(detail).T
                np.testing.assert_allclose(
                    reference - prediction, np.repeat([1, 2, 3, 4, 5], 81)
                )

    def test_eval_matches_public_forward(self) -> None:
        self.assertFalse(model_uses_bounded_neighbors(self.model))

        coords = np.array([[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]]])
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([0, 1, 0], dtype=np.int32)

        output_names = (
            "energy",
            "force",
            "virial",
            "atom_energy",
            "atom_virial",
        )
        coord_t = torch.tensor(
            coords, dtype=torch.float64, device=DEVICE
        ).requires_grad_(True)
        atype_t = torch.tensor(
            atom_types.reshape(1, -1), dtype=torch.int64, device=DEVICE
        )
        cell_t = torch.tensor(cells, dtype=torch.float64, device=DEVICE)
        expected = self.model.forward(
            coord_t,
            atype_t,
            cell_t,
            do_atomic_virial=True,
        )

        for layout, path in self.pt_paths.items():
            with self.subTest(layout=layout):
                dp = DeepPot(path, auto_batch_size=False)
                self.assertEqual(dp.metadata["lower_input_kind"], "graph")
                self.assertFalse(dp.metadata["bounded_neighbors"])
                actual = dict(
                    zip(
                        output_names,
                        dp.eval(coords, cells, atom_types, atomic=True),
                        strict=True,
                    )
                )
                for name in output_names:
                    np.testing.assert_allclose(
                        actual[name],
                        expected[name].detach().cpu().numpy(),
                        rtol=1e-10,
                        atol=1e-10,
                        err_msg=name,
                    )

    def test_features_match_graph_forward(self) -> None:
        """Checkpoint features match the fitting inputs of the energy forward."""
        coords = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        atom_types = np.array([0, 1], dtype=np.int32)
        coord_t = torch.tensor(coords, dtype=torch.float64, device=DEVICE)
        atype_t = torch.tensor(atom_types[None], dtype=torch.int64, device=DEVICE)
        # Nonzero statistics distinguish a full neighborhood from a fixed
        # number of slots. Capture the features used to predict the energy.
        fitting = self.model.get_dp_atomic_model().fitting_net
        with mock.patch.object(fitting, "call_graph", wraps=fitting.call_graph) as fit:
            self.model.forward(coord_t, atype_t)
        args, kwargs = fit.call_args
        descriptor = args[0]
        with torch.no_grad():
            middle = fitting.call_graph(*args, **kwargs, return_middle_output=True)[
                "middle_output"
            ]

        for layout, path in self.pt_paths.items():
            with self.subTest(layout=layout):
                dp = DeepPot(path, auto_batch_size=False)
                for actual, expected in (
                    (dp.eval_descriptor(coords, None, atom_types), descriptor),
                    (dp.eval_fitting_last_layer(coords, None, atom_types), middle),
                ):
                    np.testing.assert_allclose(
                        actual,
                        expected.detach().cpu().numpy()[None],
                        rtol=1e-10,
                        atol=1e-10,
                    )

    def test_nlist_controls_fail_without_changing_graph_semantics(self) -> None:
        path = self.pt_paths["plain"]
        with self.assertRaisesRegex(
            ValueError,
            "neighbor_list cannot be used with a full neighborhood",
        ):
            InferenceSession(
                path,
                neighbor_list=mock.sentinel.neighbor_list,
            )
        with self.assertRaisesRegex(
            ValueError,
            "only applies to bounded neighborhoods",
        ):
            InferenceSession(
                path,
                nlist_backend="native",
            )


class TestTorchLoadPtMultiTask(unittest.TestCase):
    """Multi-task `.pt` checkpoints: head selection (plain + compiled wrap)."""

    @classmethod
    def setUpClass(cls) -> None:
        # Build two single-task models with the same architecture but
        # different seeds. Distinct seeds matter so that a head-routing
        # bug (loading head_b's weights when head_a is requested, or
        # vice versa) actually shows up as an assertion failure.
        cls.model_a, params_a = _build_model_and_params(rcut=4.0, seed=42)
        cls.model_b, params_b = _build_model_and_params(rcut=4.0, seed=7)
        # The trained bias cannot be reconstructed from the model seed.
        with torch.no_grad():
            cls.model_b.atomic_model.out_bias.fill_(1.75)
        params_a["model_branch_alias"] = ["MaterialAlias"]
        params_b["model_branch_alias"] = ["MoleculeAlias"]
        cls.models = {"head_a": cls.model_a, "head_b": cls.model_b}
        cls.model_params = {"model_dict": {"head_a": params_a, "head_b": params_b}}

        cls.pt_path = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
        _save_multitask_checkpoint(
            cls.models, cls.model_params, cls.pt_path, compiled=False
        )

        cls.pt_path_compiled = tempfile.NamedTemporaryFile(
            suffix=".pt", delete=False
        ).name
        _save_multitask_checkpoint(
            cls.models, cls.model_params, cls.pt_path_compiled, compiled=True
        )

    @classmethod
    def tearDownClass(cls) -> None:
        for p in (cls.pt_path, cls.pt_path_compiled):
            if os.path.exists(p):
                os.unlink(p)

    def test_zero_head_inspects_first_branch(self) -> None:
        """Only the inspection sentinel used by show selects the first task."""
        for path in (self.pt_path, self.pt_path_compiled):
            with self.subTest(path=path):
                selected = DeepPot(path, head=0)
                named = DeepPot(path, head="head_a")
                self.assertEqual(selected.get_model_def_script(), self.model_params)
                for key, value in selected.get_model().state_dict().items():
                    torch.testing.assert_close(
                        value,
                        named.get_model().state_dict()[key],
                        rtol=0,
                        atol=0,
                    )
        for head in (-1, 1, False, True):
            with (
                self.subTest(head=head),
                self.assertRaisesRegex(ValueError, "task name"),
            ):
                DeepPot(self.pt_path, head=head)

    def test_named_head_preserves_all_branch_definitions(self) -> None:
        """Selecting a task must not discard the other tasks' metadata."""
        for path in (self.pt_path, self.pt_path_compiled):
            for head in self.models:
                with self.subTest(path=path, head=head):
                    dp = DeepPot(path, head=head)
                    self.assertEqual(dp.get_model_def_script(), self.model_params)
                    restored = EnergyModel.deserialize(dp.serialize()).to(DEVICE)
                    torch.testing.assert_close(
                        restored.state_dict(),
                        self.models[head].state_dict(),
                        rtol=0,
                        atol=0,
                    )

    def test_show_model_branch(self) -> None:
        """Inspect task names in training checkpoints with ``dp show``."""
        from deepmd.cli.show import (
            show,
        )

        for path in (self.pt_path, self.pt_path_compiled):
            with self.subTest(path=path):
                with self.assertLogs("deepmd.cli.show", level="INFO") as logs:
                    show(INPUT=path, ATTRIBUTES=["model-branch"])
                output = "\n".join(logs.output)
                self.assertIn("This is a multitask model", output)
                self.assertIn("head_a", output)
                self.assertIn("head_b", output)
                self.assertIn("RANDOM", output)

    def test_multitask_predictions(self) -> None:
        """Named, aliased and compiled checkpoints select the same physical head."""
        coords = np.random.default_rng(GLOBAL_SEED + 1).random((1, 4, 3)) * 8.0
        cell = np.eye(3).reshape(1, 9) * 10.0
        types = np.array([0, 1, 0, 1], dtype=np.int32)
        energies = {}
        for name, alias in (("head_a", "MaterialAlias"), ("head_b", "MoleculeAlias")):
            source = self.models[name]
            reference = source(
                torch.as_tensor(coords, device=DEVICE).requires_grad_(),
                torch.as_tensor(types[None], dtype=torch.int64, device=DEVICE),
                torch.as_tensor(cell, device=DEVICE),
            )
            fields = ("energy", "force", "virial")
            expected = [reference[key].detach().cpu().numpy() for key in fields]
            energies[name] = expected[0]
            predictions = {}
            for path, head in (
                (self.pt_path, name),
                (self.pt_path_compiled, name),
                (self.pt_path, alias),
                (self.pt_path_compiled, alias.swapcase()),
                (self.pt_path, name.upper()),
            ):
                with self.subTest(path=path, head=head), DeepPot(path, head=head) as dp:
                    self.assertEqual(dp.get_type_map(), source.get_type_map())
                    result = dp.eval(coords, cell, types)
                    if head == name:
                        predictions[path] = result
                    for value, target, direct in zip(
                        result, expected, predictions[path], strict=True
                    ):
                        np.testing.assert_allclose(
                            value, target, rtol=1e-10, atol=1e-10
                        )
                        np.testing.assert_array_equal(value, direct)
        self.assertFalse(np.allclose(energies["head_a"], energies["head_b"]))

    def test_default_alias_selects_branch(self) -> None:
        params = copy.deepcopy(self.model_params)
        params["model_dict"]["head_b"]["model_branch_alias"].append("Default")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "default_alias.pt")
            _save_multitask_checkpoint(self.models, params, path, compiled=False)
            with self.assertRaisesRegex(ValueError, "requires --task"):
                export_checkpoint(path, os.path.join(directory, "default.pte"))
            with DeepPot(path) as selected, DeepPot(path, head="head_b") as reference:
                for key, value in selected.get_model().state_dict().items():
                    torch.testing.assert_close(
                        value,
                        reference.get_model().state_dict()[key],
                        rtol=0,
                        atol=0,
                    )

    def test_missing_task_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Task 'no_such_head' not found"):
            DeepPot(self.pt_path, head="no_such_head")

    def test_no_task_when_no_default_raises(self) -> None:
        # Neither branch is named "Default", so omitting --task must raise.
        with self.assertRaisesRegex(ValueError, "pass --task to select one"):
            DeepPot(self.pt_path)

    def test_freeze_compiled_alias(self) -> None:
        """Freeze selects the trained branch and exports its own script."""
        from deepmd.execution.bindings.records import (
            deserialize_export_model,
        )
        from deepmd.export import (
            serialization,
        )

        with mock.patch.object(
            serialization, "deserialize_to_file", return_value=[]
        ) as export:
            export_checkpoint(self.pt_path_compiled, "unused.pte", head="moleculealias")
        data = export.call_args.args[1]
        self.assertEqual(
            data["model_def_script"],
            {**self.model_params["model_dict"]["head_b"], "task": "head_b"},
        )
        model = deserialize_export_model(data).to(DEVICE)
        torch.testing.assert_close(
            model.state_dict(), self.model_b.state_dict(), rtol=0, atol=0
        )


def _spin_eager_reference(model, COORD, ATYPE, SPIN, BOX):
    """Run the source model in eager mode and return numpy outputs."""
    natoms = len(ATYPE)
    coord_t = torch.tensor(
        COORD.reshape(1, natoms, 3), dtype=torch.float64, device=DEVICE
    ).requires_grad_(True)
    atype_t = torch.tensor([ATYPE], dtype=torch.int64, device=DEVICE)
    spin_t = torch.tensor(
        SPIN.reshape(1, natoms, 3), dtype=torch.float64, device=DEVICE
    )
    box_t = torch.tensor(BOX.reshape(1, 9), dtype=torch.float64, device=DEVICE)
    ref = model(coord_t, atype_t, spin_t, box_t)
    return {k: v.detach().cpu().numpy() for k, v in ref.items()}


class TestTorchLoadPtNativeSpinDPA4(unittest.TestCase):
    """A native-spin DPA4 checkpoint reaches the graph-spin eager runner."""

    @classmethod
    def setUpClass(cls) -> None:
        from ...cases.models.native_spin import (
            NATIVE_SPIN_CONFIG,
            _build_native_spin_model_cpu,
        )
        from ...cases.models.spin import (
            ATYPE,
            BOX,
            COORD,
            SPIN,
        )

        cls.ATYPE = ATYPE
        cls.BOX = BOX
        cls.COORD = COORD
        cls.SPIN = SPIN
        cls.model = _build_native_spin_model_cpu().to(DEVICE).eval()
        cls.ref = _spin_eager_reference(
            cls.model, cls.COORD, cls.ATYPE, cls.SPIN, cls.BOX
        )
        cls.pt_path = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
        _save_pt_checkpoint(
            cls.model,
            copy.deepcopy(NATIVE_SPIN_CONFIG),
            cls.pt_path,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if os.path.exists(cls.pt_path):
            os.unlink(cls.pt_path)

    def test_hessian_follows_atomic_and_magnetic_outputs(self) -> None:
        """The magnetic mask and both atomic outputs keep their public positions."""
        dp = DeepPot(self.pt_path, neighbor_graph_method="dense")
        inputs = (self.COORD, self.BOX, self.ATYPE)
        ordinary = dp.eval(*inputs, spin=self.SPIN, atomic=True)
        *outputs, hessian = dp.eval(*inputs, spin=self.SPIN, atomic=True, hessian=True)
        for actual, expected in zip(outputs, ordinary, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-9, equal_nan=False)
        width = np.size(self.COORD)
        self.assertEqual(hessian.shape, (1, width, width))
        self.assertGreater(np.linalg.norm(hessian), 0)

    def test_spin_checkpoint_matches_eager(self) -> None:
        dp = DeepPot(
            self.pt_path,
            neighbor_graph_method="dense",
        )
        self.assertTrue(dp.has_spin)
        self.assertEqual(dp.metadata["lower_input_kind"], "graph")
        self.assertEqual(dp.session.graph.inputs.search.builder(1), "dense")

        energy, force, virial, force_mag, mask_mag = dp.eval(
            self.COORD,
            self.BOX,
            self.ATYPE,
            atomic=False,
            spin=self.SPIN,
        )
        for name, actual in (
            ("energy", energy),
            ("force", force),
            ("virial", virial),
            ("force_mag", force_mag),
        ):
            np.testing.assert_allclose(
                actual.reshape(-1),
                self.ref[name].reshape(-1),
                rtol=1e-10,
                atol=1e-10,
                err_msg=name,
            )
        np.testing.assert_array_equal(
            mask_mag.reshape(-1),
            self.ref["mask_mag"].reshape(-1),
        )

        first = (energy, force, virial, force_mag, mask_mag)
        types = np.asarray(self.ATYPE).reshape(-1)
        order = np.roll(np.arange(types.size), 1)
        coords = np.asarray(self.COORD).reshape(-1, 3)
        spins = np.asarray(self.SPIN).reshape(-1, 3)
        box = np.asarray(self.BOX).reshape(9)
        other_coords = coords[order].copy()
        other_coords[0, 0] += 0.05
        other_spin = spins[order] * 0.8
        other_box = box.copy()
        other_box[0] = 13.2
        second = dp.eval(other_coords, other_box, types[order], spin=other_spin)
        batch = dp.eval(
            np.stack([coords, other_coords]),
            np.stack([box, other_box]),
            np.stack([types, types[order]]),
            spin=np.stack([spins, other_spin]),
            mixed_type=True,
        )
        for actual, left, right in zip(batch, first, second, strict=True):
            np.testing.assert_allclose(
                actual,
                np.concatenate([left, right]),
                rtol=1e-9,
                atol=1e-10,
                equal_nan=False,
            )


class TestTorchLoadPtSpinMultiTask(unittest.TestCase):
    """Multi-task `.pt` checkpoint with spin heads on every branch."""

    @classmethod
    def setUpClass(cls) -> None:
        from ...cases.models.spin import (
            ATYPE,
            BOX,
            COORD,
            SPIN,
            SPIN_CONFIG,
        )

        cls.ATYPE = ATYPE
        cls.BOX = BOX
        cls.COORD = COORD
        cls.SPIN = SPIN

        # Two spin heads with the same architecture but built from independent
        # random init (different seeds) so we can detect head-routing bugs.
        cfg_a = copy.deepcopy(SPIN_CONFIG)
        cfg_a["descriptor"]["seed"] = 42
        cfg_a["fitting_net"]["seed"] = 42
        cfg_b = copy.deepcopy(SPIN_CONFIG)
        cfg_b["descriptor"]["seed"] = 7
        cfg_b["fitting_net"]["seed"] = 7

        cls.model_a = (
            get_model(copy.deepcopy(cfg_a)).to(torch.float64).to(DEVICE).eval()
        )
        cls.model_b = (
            get_model(copy.deepcopy(cfg_b)).to(torch.float64).to(DEVICE).eval()
        )

        wrapper = ModelState(
            {"head_a": cls.model_a, "head_b": cls.model_b},
            model_params={"model_dict": {"head_a": cfg_a, "head_b": cfg_b}},
        )
        cls.pt_path = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
        torch.save({"model": wrapper.state_dict()}, cls.pt_path)

    @classmethod
    def tearDownClass(cls) -> None:
        if os.path.exists(cls.pt_path):
            os.unlink(cls.pt_path)

    def _eager_ref(self, model) -> dict:
        return _spin_eager_reference(model, self.COORD, self.ATYPE, self.SPIN, self.BOX)

    def test_each_head_matches_its_eager_reference(self) -> None:
        for head, src in (("head_a", self.model_a), ("head_b", self.model_b)):
            dp = DeepPot(self.pt_path, head=head)
            self.assertTrue(dp.has_spin, msg=f"head={head}")
            self.assertEqual(dp.use_spin, [True, False], msg=f"head={head}")

            ref = self._eager_ref(src)
            e, f, v, _ae, _av, fm, _mm = dp.eval(
                self.COORD, self.BOX, self.ATYPE, atomic=True, spin=self.SPIN
            )
            np.testing.assert_allclose(
                e.reshape(-1),
                ref["energy"].reshape(-1),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"head={head}, energy",
            )
            np.testing.assert_allclose(
                f.reshape(-1),
                ref["force"].reshape(-1),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"head={head}, force",
            )
            np.testing.assert_allclose(
                fm.reshape(-1),
                ref["force_mag"].reshape(-1),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"head={head}, force_mag",
            )
            np.testing.assert_allclose(
                v.reshape(-1),
                ref["virial"].reshape(-1),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"head={head}, virial",
            )

    def test_distinct_heads_produce_distinct_outputs(self) -> None:
        """Sanity check that head_a and head_b really are different models."""
        dp_a = DeepPot(self.pt_path, head="head_a")
        dp_b = DeepPot(self.pt_path, head="head_b")
        e_a = dp_a.eval(self.COORD, self.BOX, self.ATYPE, atomic=False, spin=self.SPIN)[
            0
        ]
        e_b = dp_b.eval(self.COORD, self.BOX, self.ATYPE, atomic=False, spin=self.SPIN)[
            0
        ]
        self.assertFalse(
            np.allclose(e_a, e_b),
            "head_a and head_b produced identical outputs — head selection "
            "may be loading the wrong weights",
        )


if __name__ == "__main__":
    unittest.main()
