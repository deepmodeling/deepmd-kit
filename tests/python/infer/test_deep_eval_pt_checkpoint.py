# SPDX-License-Identifier: LGPL-3.0-or-later
"""Restore training checkpoints for eager inference and export selected heads."""

import copy
import tempfile
import unittest
from pathlib import (
    Path,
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
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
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
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.checkpoint import (
    export_checkpoint,
)
from deepmd.export.serialization import (
    serialize_from_file,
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

from ...cases.paths import (
    REFERENCE,
)
from ...cases.seed import (
    GLOBAL_SEED,
)
from ...cases.training.checkpoints import (
    _build_graph_dpa1_model_and_params,
    _build_model_and_params,
    _save_pt_checkpoint,
)
from ..support.dpa4c_graph import (
    activate_charge_projection,
)
from ..support.energy import (
    _assert_energy_outputs,
)


def test_pt_expt_hybrid_predictions(tmp_path: Path) -> None:
    """A pt_expt checkpoint retains vacant slots on both sides of a child cutoff."""
    checkpoint = REFERENCE / "pt_expt" / "hybrid.pt"
    compiled = tmp_path / "hybrid.pt2"
    export_checkpoint(str(checkpoint), str(compiled))
    distances = [1.25, 3.999999, 4.0, 4.000001, 5.0]
    coordinates = np.zeros((len(distances), 2, 3))
    coordinates[:, 1, 0] = distances
    # The dimer lies on the x axis. The two atomic forces are opposite.
    energy = np.array(
        [
            -0.327412338804217,
            -0.3795717729537734,
            -0.379571774860785,
            -0.3795717767677934,
            -0.3803377362073557,
        ]
    )
    force = np.zeros_like(coordinates)
    force[:, 1, 0] = [
        0.08147997635535363,
        0.001907013300271485,
        0.0019070099445956997,
        0.0019070065889275928,
        0.00011496201810911217,
    ]
    force[:, 0, 0] = -force[:, 1, 0]
    virial = np.zeros((len(distances), 9))
    virial[:, 0] = np.asarray(distances) * force[:, 1, 0]
    portable = tmp_path / "hybrid.dp"
    save_dp_model(str(portable), serialize_from_file(str(checkpoint)))
    with DeepPot(portable, auto_batch_size=False) as potential:
        reference = potential.predict(coordinates, None, [0, 1], output="energy")
        np.testing.assert_allclose(
            reference["energy"], energy[:, None], rtol=1e-11, atol=1e-11
        )
    for path in (checkpoint, compiled):
        with DeepPot(path, auto_batch_size=False, nlist_backend="native") as potential:
            actual = potential.eval(coordinates, None, [0, 1])
            for value, expected in zip(
                actual, (energy[:, None], force, virial), strict=True
            ):
                np.testing.assert_allclose(value, expected, rtol=1e-11, atol=1e-11)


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


def _checkpoint_directory(cls: type[unittest.TestCase]) -> Path:
    directory = tempfile.TemporaryDirectory()
    cls.addClassCleanup(directory.cleanup)
    return Path(directory.name)


class TestTorchLoadPt(unittest.TestCase):
    """Predictions from a checkpoint match the source model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.model_params = _build_model_and_params()
        cls.directory = _checkpoint_directory(cls)
        cls.pt_path = str(cls.directory / "plain.pt")
        cls.compiled = str(cls.directory / "compiled.pt")
        _save_pt_checkpoint(cls.model, cls.model_params, cls.pt_path)
        _save_pt_checkpoint(cls.model, cls.model_params, cls.compiled, compiled=True)

    def test_metadata_accessors(self) -> None:
        de = InferenceSession(self.pt_path)
        self.addCleanup(de.close)
        self.assertAlmostEqual(de.get_rcut(), self.model.get_rcut())
        self.assertEqual(de.get_type_map(), self.model.get_type_map())
        self.assertEqual(de.get_ntypes(), len(self.model.get_type_map()))
        self.assertEqual(de.get_dim_fparam(), 0)
        self.assertEqual(de.get_dim_aparam(), 0)
        self.assertEqual(de.metadata["lower_input_kind"], "graph")
        self.assertTrue(de.metadata["bounded_neighbors"])
        self.assertFalse(de.has_spin)

    def test_single_task_rejects_unknown_head(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown task 'missing'"):
            DeepPot(self.pt_path, head="missing")

    def test_nlist_controls_remain_available(self) -> None:
        with DeepPot(self.pt_path, neighbor_list=mock.sentinel.neighbor_list) as dp:
            self.assertIs(
                dp.session.graph.inputs.search.neighbor_list,
                mock.sentinel.neighbor_list,
            )
        with DeepPot(self.pt_path, nlist_backend="native") as dp:
            self.assertTrue(dp.metadata["bounded_neighbors"])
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
            with self.subTest(source=source), potential:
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
                _assert_energy_outputs(outputs, ref)

    def test_unsupported_extension_raises(self) -> None:
        """Unsupported model suffixes produce an explicit error."""
        bogus = str(self.directory / "model.pth")
        torch.save({"model": {}}, bogus)
        with self.assertRaisesRegex(ValueError, "Unsupported model file"):
            InferenceSession(bogus)


@pytest.mark.parametrize(
    "frames, builder_name",
    [(1, "build_neighbor_graph_fused"), (2, "build_neighbor_graph_cell")],
)
def test_cell_builder_uses_cpu(frames: int, builder_name: str) -> None:
    """Both cell builders receive CPU inputs even when inference runs on CUDA."""
    with mock.patch(
        "deepmd.execution.neighbor.cell_graph_builder.is_cell_search_available",
        return_value=True,
    ):
        search = NeighborSearch(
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

    with mock.patch(
        f"deepmd.execution.neighbor.cell_graph_builder.{builder_name}",
        return_value=mock.sentinel.graph,
    ) as builder:
        actual = search._build_eval_graph(
            np.zeros((frames, 6)),
            np.zeros((frames, 2), dtype=np.int64),
            np.tile(np.eye(3).reshape(1, 9), (frames, 1)),
        )
    assert actual is mock.sentinel.graph
    for value in builder.call_args.args[:3]:
        assert value.device.type == "cpu"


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
    with DeepEval(path, auto_batch_size=False, nlist_backend="native") as dp:
        for atomic, key in ((True, kind), (False, f"global_{kind}")):
            with mock.patch.object(
                torch.autograd, "grad", wraps=torch.autograd.grad
            ) as grad:
                prediction = dp.eval(
                    coords, None, types, atomic=atomic, mixed_type=True
                )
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
            np.testing.assert_allclose(
                atom_virial.sum(2), virial, rtol=1e-10, atol=1e-10
            )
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
    descriptor = {"seed": GLOBAL_SEED, "add_chg_spin_ebd": True}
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
    if preset == "dpa4c-mini":
        activate_charge_projection(model)
    path = str(tmp_path / "property.pt")
    coords = np.random.default_rng(GLOBAL_SEED).uniform(0, 3, (2, 8, 3))
    types = np.tile(np.arange(8) % 2, (2, 1))
    types[1, 2:] = -1
    states = np.array([[0.0, 1.0], [1.0, 2.0]])
    inputs = (
        torch.as_tensor(coords, device=DEVICE),
        torch.as_tensor(types, device=DEVICE),
    )
    conditions = torch.as_tensor(states, device=DEVICE)
    with torch.no_grad():
        reference = model(*inputs, charge_spin=conditions)
        neutral = model(*inputs, charge_spin=conditions[:1].expand_as(conditions))
    assert not torch.allclose(reference["gap"][1], neutral["gap"][1])
    _save_pt_checkpoint(model, params, path)
    with DeepEval(path, auto_batch_size=False) as evaluator:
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
        directory = _checkpoint_directory(cls)
        cls.pt_paths = {
            "plain": str(directory / "plain.pt"),
            "compiled": str(directory / "compiled.pt"),
        }
        _save_pt_checkpoint(cls.model, cls.model_params, cls.pt_paths["plain"])
        _save_pt_checkpoint(
            cls.model, cls.model_params, cls.pt_paths["compiled"], compiled=True
        )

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

    def test_frame_and_type_boundaries(self) -> None:
        """Preserve explicit frames and reject lossy type conversions before search."""
        coords = np.arange(12).reshape(1, 4, 3)
        with DeepPot(self.pt_paths["plain"]) as dp:
            for evaluate, types, message in (
                (dp.predict, [0, 1], "coordinates"),
                (dp.eval_descriptor, [0, 1, 0, 1.5], "integer"),
                (dp.predict, [0, 1, 0, 2**32 + 1], "atom types"),
                (dp.eval_descriptor, [0, 1, 0, 2], "atom types"),
            ):
                with (
                    self.subTest(types=types),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    evaluate(coords, None, types)

    def test_unsigned_host_coordinates(self) -> None:
        """Both directions of a bond require signed displacements."""
        positions = np.array([[[0, 0, 0], [1, 0, 0]]], dtype=np.uint8)
        with DeepPot(self.pt_paths["plain"], neighbor_graph_method="dense") as dp:
            actual = dp.eval(positions, None, [0, 1])
            expected = dp.eval(positions.astype(np.float64), None, [0, 1])
            self.assertGreater(np.max(np.abs(expected[1])), 1e-8)
            for value, reference in zip(actual, expected, strict=True):
                np.testing.assert_allclose(value, reference, atol=1e-10, rtol=1e-10)

    def test_hessian_is_requested_per_call(self) -> None:
        """A padded batch differentiates each frame without changing later requests."""
        dp = DeepPot(self.pt_paths["compiled"])
        self.addCleanup(dp.close)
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

    def test_eval_matches_public_forward(self) -> None:
        self.assertFalse(model_uses_bounded_neighbors(self.model))

        coords = np.array([[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]]])
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([0, 1, 0], dtype=np.int32)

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
            with (
                self.subTest(layout=layout),
                DeepPot(path, auto_batch_size=False) as dp,
            ):
                self.assertEqual(dp.metadata["lower_input_kind"], "graph")
                self.assertFalse(dp.metadata["bounded_neighbors"])
                actual = dp.eval(coords, cells, atom_types, atomic=True)
                _assert_energy_outputs(actual, expected)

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
            with (
                self.subTest(layout=layout),
                DeepPot(path, auto_batch_size=False) as dp,
            ):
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
        # Different seeds make swapped weights observable.
        cls.model_a, params_a = _build_model_and_params(rcut=4.0, seed=42)
        cls.model_b, params_b = _build_model_and_params(rcut=4.0, seed=7)
        # The trained bias cannot be reconstructed from the model seed.
        with torch.no_grad():
            cls.model_b.atomic_model.out_bias.fill_(1.75)
        params_a["info"] = {"observed_type": ["foo"]}
        params_a["model_branch_alias"] = ["MaterialAlias"]
        params_b["model_branch_alias"] = ["MoleculeAlias"]
        cls.models = {"head_a": cls.model_a, "head_b": cls.model_b}
        cls.model_params = {"model_dict": {"head_a": params_a, "head_b": params_b}}

        cls.directory = _checkpoint_directory(cls)
        cls.pt_path = str(cls.directory / "plain.pt")
        cls.pt_path_compiled = str(cls.directory / "compiled.pt")
        _save_pt_checkpoint(cls.models, cls.model_params, cls.pt_path)
        _save_pt_checkpoint(
            cls.models, cls.model_params, cls.pt_path_compiled, compiled=True
        )

    def test_zero_head_inspects_first_branch(self) -> None:
        """Only the inspection sentinel used by show selects the first task."""
        for path in (self.pt_path, self.pt_path_compiled):
            with (
                self.subTest(path=path),
                DeepPot(path, head=0) as selected,
                DeepPot(path, head="head_a") as named,
            ):
                self.assertEqual(selected.get_model_def_script(), self.model_params)
                torch.testing.assert_close(
                    selected.get_model().state_dict(),
                    named.get_model().state_dict(),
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
                with self.subTest(path=path, head=head), DeepPot(path, head=head) as dp:
                    self.assertEqual(dp.get_model_def_script(), self.model_params)
                    observed = ["foo"] if head == "head_a" else ["foo", "bar"]
                    self.assertEqual(
                        dp.get_observed_types(),
                        {"type_num": len(observed), "observed_type": observed},
                    )
                    model = self.models[head]
                    counts = dp.get_model_size()
                    for key, module in (
                        ("total", model),
                        ("descriptor", model.atomic_model.descriptor),
                        ("fitting-net", model.atomic_model.fitting_net),
                    ):
                        self.assertEqual(
                            counts[key], sum(p.numel() for p in module.parameters())
                        )
                    restored = EnergyModel.deserialize(dp.serialize()).to(DEVICE)
                    torch.testing.assert_close(
                        restored.state_dict(),
                        self.models[head].state_dict(),
                        rtol=0,
                        atol=0,
                    )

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
            energies[name] = reference["energy"].detach().cpu().numpy()
            for path in (self.pt_path, self.pt_path_compiled):
                with self.subTest(path=path, head=name), DeepPot(path, head=name) as dp:
                    self.assertEqual(dp.get_type_map(), source.get_type_map())
                    direct = dp.eval(coords, cell, types)
                    _assert_energy_outputs(direct, reference, atomic=False)
                for head in (alias, alias.swapcase(), name.upper()):
                    with (
                        self.subTest(path=path, head=head),
                        DeepPot(path, head=head) as selected,
                    ):
                        self.assertEqual(selected.get_type_map(), source.get_type_map())
                        result = selected.eval(coords, cell, types)
                        for actual, expected in zip(result, direct, strict=True):
                            np.testing.assert_array_equal(actual, expected)
        self.assertFalse(np.allclose(energies["head_a"], energies["head_b"]))

    def test_default_alias_selects_branch(self) -> None:
        params = copy.deepcopy(self.model_params)
        params["model_dict"]["head_b"]["model_branch_alias"].append("Default")
        path = str(self.directory / "default_alias.pt")
        _save_pt_checkpoint(self.models, params, path)
        with self.assertRaisesRegex(ValueError, "Select a task from"):
            export_checkpoint(path, str(self.directory / "default.pte"))
        with DeepPot(path) as selected, DeepPot(path, head="head_b") as reference:
            torch.testing.assert_close(
                selected.get_model().state_dict(),
                reference.get_model().state_dict(),
                rtol=0,
                atol=0,
            )

    def test_missing_task_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown task 'no_such_head'"):
            DeepPot(self.pt_path, head="no_such_head")

    def test_no_task_when_no_default_raises(self) -> None:
        # Neither branch is named "Default", so omitting --task must raise.
        with self.assertRaisesRegex(ValueError, "Select a task from"):
            DeepPot(self.pt_path)

    def test_freeze_compiled_alias(self) -> None:
        """The frozen program retains the canonical task and its trained offset."""
        path = str(self.directory / "selected.pte")
        export_checkpoint(self.pt_path_compiled, path, head="moleculealias")
        coords = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        with DeepPot(path) as frozen, DeepPot(self.model_b) as source:
            self.assertEqual(frozen.head, "head_b")
            self.assertEqual(
                frozen.get_model_def_script(),
                {**self.model_params["model_dict"]["head_b"], "task": "head_b"},
            )
            actual = frozen.eval(coords, None, [0, 1])
            reference = source.eval(coords, None, [0, 1])
            for value, expected in zip(actual, reference, strict=True):
                np.testing.assert_allclose(value, expected, atol=1e-10, rtol=1e-10)


def _spin_eager_reference(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: list[int],
    spin: np.ndarray,
    box: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run the source model in eager mode and return numpy outputs."""
    natoms = len(atype)
    coord_t = torch.tensor(
        coord.reshape(1, natoms, 3), dtype=torch.float64, device=DEVICE
    ).requires_grad_(True)
    atype_t = torch.tensor([atype], dtype=torch.int64, device=DEVICE)
    spin_t = torch.tensor(
        spin.reshape(1, natoms, 3), dtype=torch.float64, device=DEVICE
    )
    box_t = torch.tensor(box.reshape(1, 9), dtype=torch.float64, device=DEVICE)
    ref = model(coord_t, atype_t, spin_t, box_t)
    return {k: v.detach().cpu().numpy() for k, v in ref.items()}


class TestTorchLoadPtNativeSpinDPA4(unittest.TestCase):
    """A native-spin DPA4 checkpoint reaches the graph-spin eager runner."""

    @classmethod
    def setUpClass(cls) -> None:
        from ...cases.models.native_spin import (
            NATIVE_SPIN_CONFIG,
            build_response_model,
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
        cls.model = build_response_model(device=DEVICE)
        cls.ref = _spin_eager_reference(
            cls.model, cls.COORD, cls.ATYPE, cls.SPIN, cls.BOX
        )
        cls.pt_path = str(_checkpoint_directory(cls) / "model.pt")
        _save_pt_checkpoint(
            cls.model,
            copy.deepcopy(NATIVE_SPIN_CONFIG),
            cls.pt_path,
        )

    def test_hessian_follows_atomic_and_magnetic_outputs(self) -> None:
        """The magnetic mask and both atomic outputs keep their public positions."""
        dp = DeepPot(self.pt_path, neighbor_graph_method="dense")
        self.addCleanup(dp.close)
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
        self.addCleanup(dp.close)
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

        definitions = {}
        cls.models = {}
        for name, seed in (("head_a", 42), ("head_b", 7)):
            config = copy.deepcopy(SPIN_CONFIG)
            config["descriptor"]["seed"] = seed
            config["fitting_net"]["seed"] = seed
            definitions[name] = config
            cls.models[name] = (
                get_model(copy.deepcopy(config)).double().to(DEVICE).eval()
            )

        cls.pt_path = str(_checkpoint_directory(cls) / "model.pt")
        _save_pt_checkpoint(cls.models, {"model_dict": definitions}, cls.pt_path)

    def test_each_head_matches_its_eager_reference(self) -> None:
        inputs = self.COORD, self.BOX, self.ATYPE
        energies = {}
        for head, source in self.models.items():
            with self.subTest(head=head), DeepPot(self.pt_path, head=head) as dp:
                self.assertTrue(dp.has_spin)
                self.assertEqual(dp.use_spin, [True, False])
                ref = _spin_eager_reference(
                    source, self.COORD, self.ATYPE, self.SPIN, self.BOX
                )
                energy, force, virial, _, _, magnetic, mask = dp.eval(
                    *inputs, atomic=True, spin=self.SPIN
                )
                for name, value in (
                    ("energy", energy),
                    ("force", force),
                    ("virial", virial),
                    ("force_mag", magnetic),
                ):
                    np.testing.assert_allclose(
                        value.ravel(),
                        ref[name].ravel(),
                        rtol=1e-10,
                        atol=1e-10,
                        err_msg=f"{head} {name}",
                    )
                np.testing.assert_array_equal(mask.ravel(), ref["mask_mag"].ravel())
                energies[head] = dp.eval(*inputs, atomic=False, spin=self.SPIN)[0]
        self.assertFalse(np.allclose(energies["head_a"], energies["head_b"]))


if __name__ == "__main__":
    unittest.main()
