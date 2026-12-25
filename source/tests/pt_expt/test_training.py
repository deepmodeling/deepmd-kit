# SPDX-License-Identifier: LGPL-3.0-or-later
"""Smoke test for the pt_expt training infrastructure.

Verifies that:
1. ``get_model`` constructs a model from config
2. ``make_stat_input`` + ``compute_or_load_stat`` work
3. A few training steps run without error
4. Loss decreases over those steps
"""

import copy
import math
import os
import platform
import shutil
import tempfile
import unittest
from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.utils.dist_check import (
    compute_min_pair_margin_batch,
    pair_half_thresholds,
)
from deepmd.pt.optimizer import (
    HybridMuonOptimizer,
)
from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.infer.deep_eval import DeepEval as PtExptDeepEval
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.train import training as training_module
from deepmd.pt_expt.train.wrapper import (
    ModelWrapper,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)
from deepmd.utils.data import (
    DataRequirementItem,
)
from deepmd.utils.data_system import (
    DeepmdDataSystem,
)

from ..common.stat_file import (
    assert_energy_stat_cache_round_trip,
    energy_model_params,
)
from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)

EXAMPLE_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "examples",
    "water",
)

# Keys present on the compiled path. ``atom_virial`` is intentionally excluded:
# training never passes ``do_atomic_virial=True``, so the compiled graph is
# traced with the default (False) and per-atom virial is not emitted.
_COMPILE_PRED_KEYS = ("atom_energy", "energy", "force", "virial")
_COMPILE_TOL = {"atol": 1e-10, "rtol": 1e-10}


@REQUIRES_SUPPORTED_COMPILE
def test_finalize_compiled_lower_indexing_and_tiling(monkeypatch) -> None:
    from torch._inductor.codegen.simd import (
        SIMDScheduling,
    )

    # Start from a permissive scheduler even if another test compiled earlier.
    monkeypatch.setattr(SIMDScheduling, "_dp_force_int64_patched", False, raising=False)
    monkeypatch.setattr(
        SIMDScheduling, "can_use_32bit_indexing", staticmethod(lambda *args: True)
    )

    called = False

    def capture(module, *, options, **kwargs):
        nonlocal called
        called = True
        assert not SIMDScheduling.can_use_32bit_indexing(1, [])
        assert options["triton.max_tiles"] == 1
        return module

    monkeypatch.setattr(torch, "compile", capture)
    graph = torch.fx.Graph()
    graph.output(graph.placeholder("value"))
    training_module._finalize_compiled_lower(
        torch.fx.GraphModule(torch.nn.Module(), graph), compile_opts=None
    )
    assert called


def test_finalize_compiled_lower_relaxes_views(monkeypatch) -> None:
    """The shared compile tail preserves runtime-dependent reshape semantics."""
    graph = torch.fx.Graph()
    value = graph.placeholder("value")
    viewed = graph.call_function(torch.ops.aten.view.default, (value, (2, 3)))
    graph.output(viewed)
    traced = torch.fx.GraphModule(torch.nn.Module(), graph)

    monkeypatch.setattr(training_module, "apply_global_compile_patches", lambda: None)
    monkeypatch.setattr(torch, "compile", lambda module, **_kwargs: module)
    compiled = training_module._finalize_compiled_lower(traced, compile_opts=None)

    targets = [
        node.target for node in compiled.graph.nodes if node.op == "call_function"
    ]
    assert torch.ops.aten.view.default not in targets
    assert torch.ops.aten.reshape.default in targets


@REQUIRES_SUPPORTED_COMPILE
def test_finalize_compiled_lower_traces_element_counts_in_one_frame(
    monkeypatch,
) -> None:
    """Dynamo traces the element count of a one-element tensor without a break."""
    graph = torch.fx.Graph()
    index = graph.placeholder("index")
    count = graph.call_function(torch.ops.aten.sym_numel.default, (index,))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (index, count)))
    traced = torch.fx.GraphModule(torch.nn.Module(), graph)

    monkeypatch.setattr(training_module, "apply_global_compile_patches", lambda: None)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "compile", lambda module, **_kwargs: module)
        lowered = training_module._finalize_compiled_lower(traced, compile_opts=None)

    # Dynamo specializes an axis of length one, so the count is an integer;
    # ``fullgraph`` turns a graph break into an error.
    compiled = torch.compile(lowered, backend="eager", dynamic=True, fullgraph=True)
    index = torch.arange(1, device="cpu")
    torch.testing.assert_close(compiled(index), index + 1)


# Descriptor configs used to extend compile-correctness tests to non-trivial
# architectures.  ``precision: float64`` is set so the strict ``atol=rtol=1e-10``
# comparison holds at machine epsilon.
_DESCRIPTOR_DPA1_NO_ATTN = {
    "type": "dpa1",
    "sel": 12,
    "rcut_smth": 0.50,
    "rcut": 3.00,
    "neuron": [8, 16],
    "axis_neuron": 4,
    "attn_layer": 0,
    "precision": "float64",
    "seed": 1,
}

_DESCRIPTOR_DPA2 = {
    "type": "dpa2",
    "repinit": {
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "nsel": 18,
        "neuron": [2, 4, 8],
        "axis_neuron": 4,
        "activation_function": "tanh",
        "use_three_body": True,
        "three_body_sel": 12,
        "three_body_rcut": 3.0,
        "three_body_rcut_smth": 0.5,
    },
    "repformer": {
        "rcut": 3.0,
        "rcut_smth": 0.5,
        "nsel": 12,
        "nlayers": 2,
        "g1_dim": 8,
        "g2_dim": 5,
        "attn2_hidden": 3,
        "attn2_nhead": 1,
        "attn1_hidden": 5,
        "attn1_nhead": 1,
        "axis_neuron": 4,
        "update_h2": False,
        "update_g1_has_conv": True,
        "update_g1_has_grrg": True,
        "update_g1_has_drrd": True,
        "update_g1_has_attn": True,
        "update_g2_has_g1g1": True,
        "update_g2_has_attn": True,
        "attn2_has_gate": True,
    },
    "precision": "float64",
    "seed": 1,
    "add_tebd_to_repinit_out": False,
}

_DESCRIPTOR_DPA3 = {
    "type": "dpa3",
    "repflow": {
        "n_dim": 8,
        "e_dim": 5,
        "a_dim": 4,
        "nlayers": 2,
        "e_rcut": 3.0,
        "e_rcut_smth": 0.5,
        "e_sel": 12,
        "a_rcut": 3.0,
        "a_rcut_smth": 0.5,
        "a_sel": 8,
        "axis_neuron": 4,
    },
    "precision": "float64",
    "concat_output_tebd": False,
    "seed": 1,
}


# DPA4/SeZM uses a dedicated model type ("dpa4") with fixed descriptor and
# fitting types, so it gets a full model config rather than only a descriptor
# dict that can be swapped into ``_make_config``.
_MODEL_DPA4 = {
    "type": "dpa4",
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4",
        "sel": 20,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "seed": 1,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [0],
        "seed": 1,
    },
    "data_stat_nbatch": 1,
}


def _assert_compile_predictions_match(
    testcase: unittest.TestCase,
    out_c: dict,
    out_uc: dict,
    *,
    ctx: str = "",
) -> None:
    for key in _COMPILE_PRED_KEYS:
        testcase.assertIn(key, out_uc, f"{ctx}uncompiled missing '{key}'")
        testcase.assertIn(key, out_c, f"{ctx}compiled missing '{key}'")
        torch.testing.assert_close(
            out_c[key],
            out_uc[key],
            **_COMPILE_TOL,
            msg=f"{ctx}{key} mismatch between compiled and uncompiled",
        )


def _assert_compile_grads_match(
    testcase: unittest.TestCase,
    model_c: torch.nn.Module,
    model_uc: torch.nn.Module,
    *,
    ctx: str = "",
) -> None:
    for (name_uc, p_uc), (name_c, p_c) in zip(
        model_uc.named_parameters(),
        model_c.named_parameters(),
        strict=True,
    ):
        testcase.assertEqual(name_c, name_uc, msg=f"{ctx}parameter order mismatch")
        testcase.assertEqual(
            p_c.grad is None,
            p_uc.grad is None,
            msg=f"{ctx}gradient presence mismatch on {name_uc}",
        )
        if p_uc.grad is None or p_c.grad is None:
            continue
        torch.testing.assert_close(
            p_c.grad,
            p_uc.grad,
            **_COMPILE_TOL,
            msg=f"{ctx}grad mismatch on {name_uc}",
        )


def _make_config(data_dir: str, numb_steps: int = 5) -> dict:
    """Build a minimal config dict pointing at *data_dir*."""
    config = {
        "model": {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [6, 12],
                "rcut_smth": 0.50,
                "rcut": 3.00,
                "neuron": [8, 16],
                "resnet_dt": False,
                "axis_neuron": 4,
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [16, 16],
                "resnet_dt": True,
                "seed": 1,
            },
            "data_stat_nbatch": 1,
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_f": 1000,
            "limit_pref_f": 1,
            "start_pref_v": 0,
            "limit_pref_v": 0,
        },
        "training": {
            "training_data": {
                "systems": [
                    os.path.join(data_dir, "data_0"),
                ],
                "batch_size": 1,
            },
            "validation_data": {
                "systems": [
                    os.path.join(data_dir, "data_3"),
                ],
                "batch_size": 1,
                "numb_btch": 1,
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 5,
            "save_freq": numb_steps,
        },
    }
    return config


@pytest.mark.parametrize("resume_kind", ["init_model", "restart_model"])
def test_legacy_property_resume_preserves_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_kind: str
) -> None:
    """Real experimental init/restart and save/reload retain effective metadata."""
    from deepmd.dpmodel.output_def import (
        ModelOutputDef,
    )

    monkeypatch.chdir(tmp_path)
    config = _make_config(os.path.join(EXAMPLE_DIR, "data"))
    config["model"]["fitting_net"] = {
        "type": "property",
        "property_name": "property",
        "task_dim": 1,
        "intensive": True,
        "neuron": [4],
        "seed": 1,
        "distinguish_types": True,
    }
    config["loss"] = {"type": "property"}
    config = normalize(update_deepmd_input(config, warning=False))

    # The checkpoint passed to the trainer retains its original legacy metadata.
    legacy_params = copy.deepcopy(config["model"])
    legacy_params["fitting_net"]["distinguish_types"] = False
    source = ModelWrapper(
        get_model(copy.deepcopy(legacy_params)), model_params=legacy_params
    )
    saved_train_infos = {
        "lr": 0.001,
        "step": 3,
        "full_validation_metric": "e:mae",
        "full_validation_topk_records": [{"metric": 0.25, "step": 2}],
    }
    source.train_infos = copy.deepcopy(saved_train_infos)
    legacy_state = source.state_dict()
    legacy_state["_extra_state"]["model_params"]["fitting_net"].pop("distinguish_types")
    legacy_path = tmp_path / "legacy.pt"
    torch.save({"model": legacy_state, "optimizer": None}, legacy_path)

    trainer = get_trainer(config, **{resume_kind: str(legacy_path)})
    expected_train_infos = (
        saved_train_infos if resume_kind == "restart_model" else {"lr": 0, "step": 0}
    )
    assert trainer.start_step == expected_train_infos["step"]
    assert trainer._unwrapped.train_infos == expected_train_infos
    assert trainer.model.atomic_model.fitting_net.get_distinguish_types() is True
    assert trainer._unwrapped.model_params["fitting_net"]["distinguish_types"] is True

    trainer.save_checkpoint(trainer.start_step)
    checkpoint_path = tmp_path / "model.ckpt.pt"
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    extra_state = saved["model"]["_extra_state"]
    assert extra_state["model_params"]["fitting_net"]["distinguish_types"] is True
    assert extra_state["train_infos"] == expected_train_infos

    # Use the inference loader, which reconstructs the model from saved metadata.
    loaded = PtExptDeepEval(
        str(checkpoint_path),
        ModelOutputDef(trainer.model.atomic_output_def()),
        auto_batch_size=False,
    )
    assert loaded._dpmodel.atomic_model.fitting_net.get_distinguish_types() is True
    torch.testing.assert_close(loaded._dpmodel.state_dict(), trainer.model.state_dict())
    original = torch.load(legacy_path, map_location="cpu", weights_only=True)
    assert (
        "distinguish_types"
        not in original["model"]["_extra_state"]["model_params"]["fitting_net"]
    )


def test_pt_expt_energy_cache_round_trip_uses_fitting_outputs_only(
    tmp_path: Path,
) -> None:
    assert_energy_stat_cache_round_trip(
        lambda: get_model(energy_model_params()),
        tmp_path / "stat.hdf5",
    )


def test_pt_expt_distributed_statistics_failure_reaches_peer_rank() -> None:
    from deepmd.pt_expt.train.training import (
        Trainer,
    )

    trainer = Trainer.__new__(Trainer)
    trainer.is_distributed = True
    trainer.rank = 1
    action = Mock()

    def report_chief_failure(holder: list[bool], **_: object) -> None:
        holder[0] = True

    with (
        patch(
            "deepmd.pt_expt.train.training.dist.broadcast_object_list",
            side_effect=report_chief_failure,
        ),
        pytest.raises(RuntimeError, match="Rank 0 failed during statistics"),
    ):
        trainer._run_stat_on_chief(action, operation="statistics initialization")

    action.assert_not_called()


class TestTraining(unittest.TestCase):
    """Basic smoke test for the pt_expt training loop."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def test_get_model(self) -> None:
        """Test that get_model constructs a model from config."""
        config = _make_config(self.data_dir)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        model = get_model(config["model"])
        # model should be a torch.nn.Module
        self.assertIsInstance(model, torch.nn.Module)
        # should have parameters
        nparams = sum(p.numel() for p in model.parameters())
        self.assertGreater(nparams, 0)

    def test_neighbor_graph_method_defaults_to_auto(self) -> None:
        """Training selects the graph builder automatically unless overridden."""
        config = _make_config(self.data_dir)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        self.assertEqual(config["training"]["neighbor_graph_method"], "auto")

    def test_cuda_graph_default_and_fallback(self) -> None:
        """A dense descriptor keeps its ordinary step even on CUDA."""
        config = update_deepmd_input(_make_config(self.data_dir), warning=False)
        self.assertNotIn(
            "enable_cuda_graph", normalize(copy.deepcopy(config))["training"]
        )
        config["training"]["enable_cuda_graph"] = True
        config = normalize(config)
        self.assertTrue(config["training"]["enable_cuda_graph"])
        trainer = get_trainer(config)
        self.addCleanup(trainer._close_data_systems)
        self.assertIsNone(trainer.graph_policy)

    def test_cuda_graph_precompile_failure_closes_trainer(self) -> None:
        """Precompilation owns the same data streams as an optimizer step."""
        config = normalize(
            update_deepmd_input(_make_config(self.data_dir), warning=False)
        )
        trainer = get_trainer(config)
        self.addCleanup(trainer._close_data_systems)
        policy = Mock()
        train, valid = Mock(), Mock()
        with (
            patch.object(trainer, "graph_policy", policy),
            patch.dict(trainer.training_data_by_task, Default=train),
            patch.dict(trainer.validation_data_by_task, Default=valid),
            patch.object(
                trainer,
                "_precompile_outside_collectives",
                side_effect=RuntimeError("trace failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "trace failed"),
        ):
            trainer.run()
        policy.close.assert_called_once_with()
        train.close.assert_called_once_with()
        valid.close.assert_called_once_with()

    def test_cuda_graph_ragged_storage(self) -> None:
        """Reuse addresses when shrinking a full batch, clearing every tail."""
        from deepmd.pt_expt.train.cuda_graph import (
            CudaGraphStep,
            _ragged_labels,
        )

        step = CudaGraphStep.__new__(CudaGraphStep)
        step.buffers = {}
        step.graphs = {}
        step.compiled = False
        step.ranks = torch.empty((1, 4), dtype=torch.int64)
        step.schemas = {}
        full = {
            "atype": torch.ones(4, dtype=torch.int64),
            "counts": torch.tensor([4]),
            "edge_index": torch.ones(2, 4, dtype=torch.int64),
            "edge_mask": torch.ones(4, dtype=torch.bool),
        }
        key = step._layout(full["atype"], full["counts"], 4, ())
        staged = step._stage(full, key)
        step._copy(staged, full)
        self.assertEqual(staged["counts"].tolist(), [4])
        self.assertEqual(staged["label:frame_mask"].tolist(), [True])
        short = {
            "atype": full["atype"][:3],
            "counts": torch.tensor([3]),
            "edge_index": full["edge_index"][:, :0],
            "edge_mask": full["edge_mask"][:0],
        }
        key = step._layout(short["atype"], short["counts"], 0, ())
        smaller = step._stage(short, key)
        step._copy(smaller, short)
        self.assertEqual(smaller["atype"].data_ptr(), staged["atype"].data_ptr())
        self.assertEqual(smaller["atype"].tolist(), [1, 1, 1, -1])
        self.assertEqual(smaller["counts"].tolist(), [3, 1])
        self.assertEqual(smaller["label:frame_mask"].tolist(), [True, False])
        self.assertFalse(smaller["edge_mask"].any())
        self.assertFalse(smaller["edge_index"].any())
        labels = _ragged_labels(
            {"energy": torch.zeros(1), "atom_pref": torch.ones(9)}, 3, 1
        )
        self.assertEqual(labels["energy"].shape, (1, 1))
        self.assertEqual(labels["atom_pref"].shape, (3, 3))
        step.compiled = True
        first = step._layout(torch.zeros(16), torch.tensor([16]), 224, ())
        full_key = step._layout(torch.zeros(32), torch.tensor([16, 16]), 224, ())
        self.assertEqual(first, full_key)
        larger = step._layout(torch.zeros(520), torch.tensor([520]), 11200, ())
        self.assertEqual(larger[1], 576)

    def test_cuda_graph_policy_defaults_off_on_rocm(self) -> None:
        """ROCm keeps its ordinary path until it supplies a graph policy."""
        from deepmd.pt_expt.train.cuda_graph import (
            graph_stream,
        )

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch.object(torch.version, "hip", "6.0"),
        ):
            self.assertIsNone(graph_stream(None))

    def test_cuda_graph_policy_requires_cuda(self) -> None:
        from deepmd.pt_expt.train.cuda_graph import (
            graph_stream,
        )

        with patch("torch.cuda.is_available", return_value=False):
            self.assertIsNone(graph_stream(None))
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch.object(torch.version, "musa", "4.0", create=True),
        ):
            self.assertIsNone(graph_stream(None))

    def test_cuda_graph_edge_buckets(self) -> None:
        from deepmd.pt_expt.train.cuda_graph import (
            _edge_bucket,
        )

        self.assertEqual(_edge_bucket(0), 1)
        for edges in range(1, 4097):
            capacity = _edge_bucket(edges)
            self.assertGreaterEqual(capacity, edges)
            self.assertLessEqual(4 * capacity, 5 * edges)
            self.assertEqual(_edge_bucket(capacity), capacity)

    def _graph_config(self, steps: int) -> dict:
        config = _make_config(self.data_dir, numb_steps=steps)
        config["model"]["descriptor"] = {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 8,
            "precision": "float32",
            "use_amp": False,
            "seed": 1,
        }
        config["model"]["fitting_net"]["precision"] = "float32"
        config["learning_rate"]["decay_steps"] = 2
        return config

    @REQUIRES_SUPPORTED_COMPILE
    def test_cuda_graph_equal_node_edge_dimensions(self) -> None:
        """Trace a full force model at N=E, then change just the edge count."""
        from deepmd.pt_expt.train.graph_gradients import (
            GraphGradients,
            graph_loss,
        )
        from deepmd.pt_expt.utils.graph_builder import (
            build_neighbor_graph_for_method,
        )

        config = self._graph_config(3)
        config["training"]["enable_compile"] = True
        config["loss"].update(start_pref_f=1.0, limit_pref_f=1.0)
        trainer = get_trainer(normalize(update_deepmd_input(config, warning=False)))
        self.addCleanup(trainer._close_data_systems)
        joint = GraphGradients(trainer)
        device = training_module.DEVICE
        lr = torch.tensor(0.001, dtype=torch.float64, device=device)
        atype = torch.arange(32, device=device).reshape(4, 8) % 2
        axis = lr.new_tensor([0.0, 1.5])
        cube = torch.cartesian_prod(axis, axis, axis)
        # Compact clusters yield 15 or 31 pairs. The dense builder adds
        # two masked edges to the directed graph.
        for edges in (32, 64, 32):
            sizes = (3, 3, 3, 4) if edges == 32 else (6, 5, 4, 1)
            coord = lr.new_zeros((4, 8, 3))
            coord[:, :, 0] = 6 * torch.arange(8, device=device)
            for frame, size in zip(coord, sizes, strict=True):
                frame[:size] = cube[:size]
            graph = build_neighbor_graph_for_method(
                "dense", coord, atype, None, 4.0, None
            )
            self.assertEqual(len(graph.edge_mask), edges)
            values = {
                "atype": atype.flatten(),
                "counts": graph.n_node,
                "edge_index": graph.edge_index,
                "edge_vec": graph.edge_vec,
                "edge_mask": graph.edge_mask,
                "label:energy": lr.new_zeros((4, 1)),
                "label:force": lr.new_zeros((32, 3)),
                "label:find_energy": lr.new_ones(()),
                "label:find_force": lr.new_ones(()),
            }
            loss, _ = graph_loss(joint.wrapper, values, lr)
            expected = torch.autograd.grad(loss, joint.params, allow_unused=True)
            actual, _, grads = joint.local(values, lr)
            torch.testing.assert_close(actual, loss, rtol=1e-4, atol=1e-6)
            torch.testing.assert_close(grads, expected, rtol=2e-3, atol=1e-4)
            for grad, ref in zip(grads, expected, strict=True):
                if ref is not None:
                    self.assertLessEqual(
                        (grad - ref).double().norm().item(),
                        1e-5 * max(1.0, ref.double().norm().item()),
                    )
        self.assertEqual(len(joint.compiled), 1)

    def test_cuda_graph_training(self) -> None:
        """Replay fresh frames and a short batch with the same updates as eager."""
        self._check_cuda_graph_training(compile_step=False)

    @REQUIRES_SUPPORTED_COMPILE
    def test_cuda_graph_training_compiled(self) -> None:
        """Compile both derivatives before replaying them on fresh frames."""
        self._check_cuda_graph_training(compile_step=True)

    def _check_cuda_graph_training(self, *, compile_step: bool) -> None:
        if (
            training_module.DEVICE.type != "cuda"
            or torch.version.hip is not None
            or getattr(torch.version, "musa", None) is not None
        ):
            self.skipTest("requires NVIDIA CUDA")
        # A larger frame count grows the backing storage. Returning to a
        # warmed shape must not trigger an Inductor compile during capture.
        sizes = (
            (2, 2, 2, 2, 5, 2, 2, 1, 1, 1, 1)
            if compile_step
            else (2, 2, 2, 2, 1, 2, 1, 1, 1, 1)
        )
        config = self._graph_config(len(sizes))
        config["training"]["disp_avg"] = True
        config["loss"].update(start_pref_pf=1.0, limit_pref_pf=1.0, use_default_pf=True)
        config["training"]["training_data"]["batch_size"] = max(sizes)
        config = normalize(update_deepmd_input(config, warning=False))
        eager = get_trainer(copy.deepcopy(config))
        self.addCleanup(eager._close_data_systems)
        config["training"]["enable_cuda_graph"] = True
        config["training"]["enable_compile"] = compile_step
        replay = get_trainer(config)
        self.addCleanup(replay._close_data_systems)
        replay.model.load_state_dict(eager.model.state_dict())
        self.assertIsNotNone(replay.graph_policy)
        snapshots = []
        graph = replay.graph_policy.graph
        for step, size in enumerate(sizes):
            inputs, labels = eager.get_data()
            for batch in (inputs, labels):
                for key, tensor in batch.items():
                    if tensor is not None and tensor.ndim:
                        batch[key] = tensor[:size]
            if step >= 7:
                # The flat batch needs both node and frame padding.
                inputs["atype"] = inputs["atype"].flatten()
                inputs["n_node"] = inputs["atype"].new_tensor([len(inputs["atype"])])
                inputs["coord"] = inputs["coord"].reshape(-1, 3)
                labels["force"] = labels["force"].reshape(-1, 3)
                # LMDB repeats each atom's force weight on the flat axis.
                labels["atom_pref"] = torch.linspace(
                    0.5,
                    1.5,
                    len(inputs["atype"]),
                    device=inputs["atype"].device,
                    dtype=labels["force"].dtype,
                ).repeat_interleave(3)
            losses = []
            for trainer in (eager, replay):
                task = trainer.select_task(trainer.training_tasks)
                with patch.object(trainer, "get_data", return_value=(inputs, labels)):
                    result = trainer.train_step(task, step)
                    losses.append(result.payload["loss"])
            torch.testing.assert_close(*losses, rtol=1e-4, atol=1e-6)
            if snapshots:
                torch.testing.assert_close(
                    replay.metric_accumulator.average(task.key)["rmse"],
                    sum(float(x) for x in snapshots) / len(snapshots),
                    rtol=1e-6,
                    atol=1e-7,
                )
            snapshots.append(result.train_results["rmse"].clone())
            replay.metric_accumulator.add(task.key, result.train_results)
            for capture, views, _, _ in graph.graphs.values():
                self.assertEqual(capture.pool(), graph.pool)
                for name, view in views.items():
                    self.assertEqual(view.data_ptr(), graph.buffers[name].data_ptr())
            for p, q in zip(
                eager.wrapper.parameters(), replay.wrapper.parameters(), strict=True
            ):
                torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-6)
                if compile_step and p.grad is not None:
                    # Near cancellation, even two FP32 scatter reductions of
                    # the same batch can differ in individual entries. Use
                    # the fused DPA4 pointwise bounds and check the whole
                    # gradient at a tighter relative tolerance as well.
                    torch.testing.assert_close(q.grad, p.grad, rtol=2e-3, atol=1e-4)
                    self.assertLessEqual(
                        (q.grad - p.grad).double().norm().item(),
                        1e-5 * max(1.0, p.grad.double().norm().item()),
                    )
                else:
                    torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-5)
                expected = eager.optimizer.state[p]
                actual = replay.optimizer.state[q]
                self.assertEqual(actual.keys(), expected.keys())
                for name, value in expected.items():
                    if name == "step":
                        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
                    elif name == "exp_avg":
                        # Signed moments inherit cancellation in the scatter.
                        torch.testing.assert_close(
                            actual[name], value, rtol=1e-4, atol=2e-5
                        )
                        self.assertLessEqual(
                            (actual[name] - value).double().norm().item(),
                            1e-5 * max(1.0, value.double().norm().item()),
                        )
                    else:
                        torch.testing.assert_close(
                            actual[name], value, rtol=1e-4, atol=1e-5
                        )
        self.assertGreater(graph.hits, 0)
        if compile_step:
            # Force a miss on a warmed layout with no free capture slots.
            graph.release()
            replay.optimizer.zero_grad(set_to_none=True)
            hits = graph.hits
            with patch("deepmd.pt_expt.train.cuda_graph._MAX_GRAPHS", 0):
                result = graph.run(inputs, labels, replay.scheduler.get_last_lr()[0])
            self.assertIsNotNone(result)
            self.assertEqual(graph.hits, hits)
            self.assertFalse(graph.graphs)
            self.assertTrue(
                any(p.grad is not None for p in replay.wrapper.parameters())
            )

    def test_trainer_installs_resolved_graph_method(self) -> None:
        """The trainer installs the concrete graph backend on graph models."""
        config = _make_config(self.data_dir)
        config["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        with patch(
            "deepmd.pt.utils.nv_nlist.is_nv_available",
            return_value=False,
        ):
            trainer = get_trainer(config)
        self.assertEqual(trainer.model.neighbor_graph_method, "dense")

    def test_explicit_graph_method_rejects_ineligible_model(self) -> None:
        config = _make_config(self.data_dir)
        config["training"]["neighbor_graph_method"] = "nv"
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        with self.assertRaisesRegex(ValueError, "graph-eligible"):
            get_trainer(config)

    def test_supported_optimizers_construct(self) -> None:
        for optimizer_type, optimizer_class in (
            ("AdamW", torch.optim.AdamW),
            ("HybridMuon", HybridMuonOptimizer),
        ):
            with self.subTest(optimizer_type=optimizer_type):
                config = _make_config(self.data_dir)
                config["optimizer"] = {"type": optimizer_type}
                config = update_deepmd_input(config, warning=False)
                config = normalize(config)

                trainer = get_trainer(config)

                self.assertIsInstance(trainer.optimizer, optimizer_class)

    def test_unsupported_optimizer_has_clear_error(self) -> None:
        config = _make_config(self.data_dir)
        config["optimizer"] = {"type": "LKF"}
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        with self.assertRaisesRegex(ValueError, "Unsupported optimizer type: LKF"):
            get_trainer(config)

    def _run_training(
        self,
        config: dict,
        prepare: Callable[["training_module.Trainer"], None] | None = None,
    ) -> "training_module.Trainer":
        """Run training, verify lcurve + checkpoint creation, return the trainer.

        ``prepare`` may adjust the trainer before the first step.
        """
        tmpdir = tempfile.mkdtemp(prefix="pt_expt_train_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer = get_trainer(config)
                if prepare is not None:
                    prepare(trainer)
                trainer.run()

                # Read lcurve to verify training ran
                lcurve_path = os.path.join(tmpdir, "lcurve.out")
                self.assertTrue(os.path.exists(lcurve_path), "lcurve.out not created")

                with open(lcurve_path) as f:
                    lines = [l for l in f.readlines() if not l.startswith("#")]
                self.assertGreater(len(lines), 0, "lcurve.out is empty")

                # Verify checkpoint was saved
                ckpt_files = [f for f in os.listdir(tmpdir) if f.endswith(".pt")]
                self.assertGreater(len(ckpt_files), 0, "No checkpoint files saved")
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return trainer

    def test_training_loop(self) -> None:
        """Run a few training steps and verify outputs."""
        config = _make_config(self.data_dir, numb_steps=5)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        self._run_training(config)

    @pytest.mark.timeout(60)
    def test_zero_start_warmup_schedulers_construct(self) -> None:
        """Cosine and WSD warmup must initialize LambdaLR without division by zero."""
        for schedule_type in ("cosine", "wsd"):
            with self.subTest(schedule_type=schedule_type):
                config = _make_config(self.data_dir, numb_steps=4)
                config["learning_rate"] = {
                    "type": schedule_type,
                    "start_lr": 1e-3,
                    "stop_lr": 1e-5,
                    "warmup_steps": 1,
                }
                config = update_deepmd_input(config, warning=False)
                config = normalize(config)

                tmpdir = tempfile.mkdtemp(prefix=f"pt_expt_{schedule_type}_warmup_")
                old_cwd = os.getcwd()
                try:
                    os.chdir(tmpdir)
                    trainer = get_trainer(config)

                    self.assertEqual(trainer.lr_schedule.value(0), 0.0)
                    self.assertEqual(trainer.scheduler.get_last_lr(), [0.0])
                    self.assertTrue(
                        all(
                            group["initial_lr"] == trainer.lr_schedule.start_lr
                            for group in trainer.optimizer.param_groups
                        )
                    )
                finally:
                    os.chdir(old_cwd)
                    shutil.rmtree(tmpdir, ignore_errors=True)

    @patch("deepmd.pt_expt.train.validation.FullValidator.evaluate_all_systems")
    def test_full_validation_loop(self, mocked_eval) -> None:
        """Run pt_expt full validation and verify best-checkpoint outputs."""
        mocked_eval.side_effect = [
            {"mae_e_per_atom": 1.0},
            {"mae_e_per_atom": 0.5},
        ]
        config = _make_config(self.data_dir, numb_steps=2)
        config["training"]["save_freq"] = 100
        config["validating"] = {
            "full_validation": True,
            "validation_freq": 1,
            "save_best": True,
            "max_best_ckpt": 1,
            "validation_metric": "E:MAE",
            "full_val_file": "val.log",
            "full_val_start": 0.0,
        }
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_full_validation_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer = get_trainer(config)
                self.assertIsNotNone(trainer.full_validator)
                trainer.run()

                self.assertTrue(os.path.exists("best.ckpt-2.t-1.pt"))
                self.assertFalse(os.path.exists("best.ckpt-1.t-1.pt"))
                with open("val.log") as fp:
                    val_lines = [
                        line for line in fp.readlines() if not line.startswith("#")
                    ]
                self.assertEqual(len(val_lines), 2)
                self.assertEqual(
                    trainer._unwrapped.train_infos["full_validation_topk_records"],
                    [{"metric": 0.5, "step": 2}],
                )
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @patch("deepmd.pt_expt.train.validation.FullValidator.evaluate_all_systems")
    def test_ema_full_validation_selects_its_own_best(self, mocked_eval) -> None:
        """The EMA flow keeps a separate log, best prefix and best record."""
        # Both flows evaluate at every step, the live one first.
        mocked_eval.side_effect = [
            {"mae_e_per_atom": 1.0},
            {"mae_e_per_atom": 2.0},
            {"mae_e_per_atom": 3.0},
            {"mae_e_per_atom": 0.5},
        ]
        config = _make_config(self.data_dir, numb_steps=2)
        config["training"]["save_freq"] = 100
        config["training"]["enable_ema"] = True
        config["loss"]["symm_virial"] = True
        config["validating"] = {
            "full_validation": True,
            "ema_full_validation": True,
            "validation_freq": 1,
            "validation_metric": "E:MAE",
            "full_val_start": 0.0,
        }
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_ema_full_validation_")
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            trainer = get_trainer(config)
            self.assertIsNotNone(trainer.full_validator)
            self.assertIsNotNone(trainer.ema_full_validator)
            for validator in (trainer.full_validator, trainer.ema_full_validator):
                self.assertIs(
                    validator.state_store["full_validation_symm_virial"], True
                )
            trainer.run()

            # The live flow improves at step 1, the EMA flow at step 2.
            self.assertTrue(os.path.exists("best.ckpt-1.t-1.pt"))
            self.assertTrue(os.path.exists("best_ema.ckpt-2.t-1.pt"))
            self.assertTrue(os.path.exists("val.log"))
            self.assertTrue(os.path.exists("val_ema.log"))
            self.assertEqual(
                trainer.model_ema.validation_state["full_validation_topk_records"],
                [{"metric": 0.5, "step": 2}],
            )

            # The EMA best checkpoint carries the smoothed weights.
            best_ema = torch.load("best_ema.ckpt-2.t-1.pt", weights_only=True)
            live = torch.load("best.ckpt-1.t-1.pt", weights_only=True)
            self.assertTrue(
                any(
                    not torch.equal(value, live["model"][key])
                    for key, value in best_ema["model"].items()
                    if isinstance(value, torch.Tensor)
                    and torch.is_floating_point(value)
                )
            )
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_ema_full_validation_is_ignored_without_ema(self) -> None:
        """The flow stays inactive when EMA itself is disabled."""
        config = _make_config(self.data_dir, numb_steps=2)
        config["validating"] = {
            "ema_full_validation": True,
            "validation_freq": 1,
            "full_val_start": 0.0,
        }
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_ema_full_validation_off_")
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            trainer = get_trainer(config)
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

        self.assertIsNone(trainer.full_validator)
        self.assertIsNone(trainer.ema_full_validator)

    def _train_with_npy_force_norm(self, compiled: bool) -> None:
        config = _make_config(self.data_dir, numb_steps=1)
        config["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
        config["loss"].update(loss_func="mae", f_use_norm=True)
        config["training"]["enable_compile"] = compiled
        self._run_training(normalize(update_deepmd_input(config, warning=False)))

    def test_graph_training_with_npy_force_norm(self) -> None:
        self._train_with_npy_force_norm(False)

    @REQUIRES_SUPPORTED_COMPILE
    def test_compiled_graph_training_with_npy_force_norm(self) -> None:
        self._train_with_npy_force_norm(True)

    def test_training_loop_dpa4(self) -> None:
        """Run a few DPA4/SeZM training steps (model type "dpa4" dispatch)."""
        config = _make_config(self.data_dir, numb_steps=5)
        config["model"] = copy.deepcopy(_MODEL_DPA4)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        self.assertEqual(config["model"]["type"], "dpa4")
        self._run_training(config)

    def test_training_loop_dpa4_long_range(self) -> None:
        """Train DPA4/SeZM with a periodic latent-charge long-range module.

        The module is registered in the DPA4 input schema and evaluated on the
        graph lower the model already trains through, so its energy takes part
        in the loss without a separate training route.
        """
        config = _make_config(self.data_dir, numb_steps=5)
        config["model"] = copy.deepcopy(_MODEL_DPA4)
        config["model"]["long_range"] = {
            "type": "latent_charge",
            "channels": 1,
            "periodic": True,
            "charge_net": {"neuron": [8, 8], "seed": 1},
            "kernel": {"type": "les", "alpha": 0.8},
            "charge_constraint": {"source": "neutral"},
        }
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        self._run_training(config)

    @REQUIRES_SUPPORTED_COMPILE
    def test_training_loop_compiled(self) -> None:
        """Run a few training steps with torch.compile enabled."""
        config = _make_config(self.data_dir, numb_steps=5)
        config["training"]["enable_compile"] = True
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        self._run_training(config)

    @REQUIRES_SUPPORTED_COMPILE
    def test_training_loop_compiled_bridged(self) -> None:
        """Run compiled training of a ZBL-bridged DPA4C composition.

        The composition has no single fitting net, so the buffers the compiled
        graph reads per call belong to its atomic model alone. The contact
        clamp records the contacts of every batch outside the compiled graph:
        edges started above every contact end at the shortest ones.
        """
        config = _make_config(self.data_dir, numb_steps=5)
        config["model"] = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 8,
                "seed": 1,
            },
            "fitting_net": {"neuron": [16, 16], "seed": 1},
            "bridging_method": "zbl",
            "data_stat_nbatch": 1,
        }
        config["training"]["enable_compile"] = True
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        def start_above_every_contact(trainer: "training_module.Trainer") -> None:
            clamp = trainer.model.atomic_model.models[0].descriptor.contact_clamp
            with torch.no_grad():
                clamp.edges[:2, :2] = 10.0

        trainer = self._run_training(config, prepare=start_above_every_contact)
        clamp = trainer.model.atomic_model.models[0].descriptor.contact_clamp
        edges = clamp.edges
        # Only a contact below the covalent start of its pair enters the record:
        # the O-H bond of the water frames does, the O-O and H-H separations do
        # not and keep the covalent start as their edge.
        self.assertTrue(torch.isfinite(clamp.contacts[0, 1]).all())
        self.assertTrue((edges[:2, :2] < 10.0).all())
        self.assertAlmostEqual(edges[0, 1].item(), clamp.contacts[0, 1, -1].item())
        self.assertLess(edges[0, 1].item(), 1.2)

    @REQUIRES_SUPPORTED_COMPILE
    def test_training_loop_compiled_zbl(self) -> None:
        """Run compiled training of a composition on the dense route.

        The tabulated pair potential has no graph lower, so the composition
        trains through the dense compiled forward; it has no single fitting
        net, so the buffers that forward reads per call belong to its atomic
        model alone.
        """
        config = _make_config(self.data_dir, numb_steps=5)
        config["model"] = {
            # The table carries three element columns.
            "type_map": ["O", "H", "B"],
            "use_srtab": os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "pt",
                "model",
                "water",
                "data",
                "zbl_tab_potential",
                "H2O_tab_potential.txt",
            ),
            "smin_alpha": 0.1,
            "sw_rmin": 0.2,
            "sw_rmax": 1.0,
            "descriptor": copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN),
            "fitting_net": copy.deepcopy(config["model"]["fitting_net"]),
            "data_stat_nbatch": 1,
        }
        config["training"]["enable_compile"] = True
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        self._run_training(config)

    @REQUIRES_SUPPORTED_COMPILE
    def test_training_loop_compiled_silu(self) -> None:
        """Run compiled training with silu activation."""
        config = _make_config(self.data_dir, numb_steps=5)
        config["model"]["descriptor"]["activation_function"] = "silu"
        config["model"]["fitting_net"]["activation_function"] = "silu"
        config["training"]["enable_compile"] = True
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        self._run_training(config)


class TestCompiledModelGetattr(unittest.TestCase):
    """Unit tests for _CompiledModel attribute delegation.

    These tests do not require example data or torch.compile — they use a
    lightweight mock original_model to verify that __getattr__ correctly
    forwards unknown attributes/methods to the wrapped original model.
    Compilation is lazy, so no compiled graph is needed for construction.
    """

    def _make_compiled_model(self):
        from deepmd.pt_expt.train.training import (
            _CompiledModel,
        )

        class _FakeModel(torch.nn.Module):
            def get_rcut(self):
                return 3.0

            def get_type_map(self):
                return ["O", "H"]

            @property
            def atomic_model(self):
                return self

            def get_descriptor(self):
                return self

        return _CompiledModel(_FakeModel(), structure_key=(7,))

    def test_delegates_method(self) -> None:
        """Unknown method calls are forwarded to original_model."""
        cm = self._make_compiled_model()
        self.assertAlmostEqual(cm.get_rcut(), 3.0)

    def test_delegates_method_returning_list(self) -> None:
        """Methods returning non-scalar values are forwarded correctly."""
        cm = self._make_compiled_model()
        self.assertEqual(cm.get_type_map(), ["O", "H"])

    def test_delegates_property(self) -> None:
        """Property access is forwarded to original_model."""
        cm = self._make_compiled_model()
        self.assertIsNotNone(cm.atomic_model)

    def test_own_attrs_not_delegated(self) -> None:
        """Attributes owned by _CompiledModel itself are NOT delegated."""
        cm = self._make_compiled_model()
        # original_model is a registered submodule and must not fall through
        # to delegation.  The compiled-graph cache is empty before the first
        # forward call (lazy compile) — accessing it must return that empty
        # dict, not delegate to original_model.
        self.assertIsInstance(cm.original_model, torch.nn.Module)
        self.assertEqual(cm._compiled_lower_by_mode, {})

    def test_missing_attr_raises(self) -> None:
        """Accessing an attribute missing from both wrapper and original raises."""
        cm = self._make_compiled_model()
        with self.assertRaises(AttributeError):
            _ = cm.nonexistent_attribute_xyz


@REQUIRES_SUPPORTED_COMPILE
class TestCompiledConsistency(unittest.TestCase):
    """Verify compiled model produces the same energy/force/virial as uncompiled."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def _check_consistency(self, activation: str | None = None) -> None:
        """Compiled model predictions match uncompiled for the given activation.

        ``activation`` overrides both descriptor and fitting-net activation
        functions when provided.  ``None`` keeps the config default (tanh).
        """
        from deepmd.pt_expt.train.training import (
            _CompiledModel,
        )

        def _build_config(enable_compile: bool) -> dict:
            config = _make_config(self.data_dir, numb_steps=1)
            # enable virial in loss so the model returns it
            config["loss"]["start_pref_v"] = 1.0
            config["loss"]["limit_pref_v"] = 1.0
            if activation is not None:
                config["model"]["descriptor"]["activation_function"] = activation
                config["model"]["fitting_net"]["activation_function"] = activation
            if enable_compile:
                config["training"]["enable_compile"] = True
                config["validating"] = {"compiled_infer": True}
            config = update_deepmd_input(config, warning=False)
            return normalize(config)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_consistency_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer = get_trainer(_build_config(enable_compile=False))
                # Uncompiled model reference
                uncompiled_model = trainer.model
                uncompiled_model.eval()

                # Build compiled model from the same weights
                trainer_compiled = get_trainer(_build_config(enable_compile=True))
                compiled_model = trainer_compiled.wrapper.model["Default"]
                self.assertIsInstance(compiled_model, _CompiledModel)

                # Copy uncompiled weights to compiled model so they match
                compiled_model.original_model.load_state_dict(
                    uncompiled_model.state_dict()
                )
                compiled_model.eval()

                # Get a batch and run both models
                input_dict, _ = trainer.get_data(is_train=True)
                coord = input_dict["coord"].detach()
                atype = input_dict["atype"].detach()
                box = input_dict.get("box")
                if box is not None:
                    box = box.detach()

                # Force is computed via autograd.grad inside the model, so
                # we cannot use torch.no_grad() here.
                coord_uc = coord.clone().requires_grad_(True)
                pred_uc = uncompiled_model(coord_uc, atype, box)

                pred_c = compiled_model(coord.clone(), atype, box)

                _assert_compile_predictions_match(self, pred_c, pred_uc)
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_compiled_matches_uncompiled(self) -> None:
        """Energy, force, virial from compiled model must match uncompiled."""
        self._check_consistency()

    def test_compiled_matches_uncompiled_silu(self) -> None:
        """Same numerical equivalence under silu activation (full model)."""
        self._check_consistency(activation="silu")

    def test_compiled_gradients_match_uncompiled(self) -> None:
        """Parameter gradients from compiled model must match uncompiled.

        Verifies second-order derivatives are correct: the loss includes
        force terms, and force is computed via autograd.grad(create_graph=True),
        so loss.backward() requires second-order differentiation through the
        make_fx-decomposed backward ops.
        """
        self._check_gradient_consistency()

    def test_compiled_dpa4_gradients_match_uncompiled(self) -> None:
        """Compiled DPA4 scalar readout preserves outputs and force-loss gradients."""
        model = copy.deepcopy(_MODEL_DPA4)
        model["descriptor"].update(
            {
                "l_schedule": [1, 1],
                "so3_readout": "mlp",
                "precision": "float64",
                "use_amp": False,
            }
        )
        model["fitting_net"]["precision"] = "float64"
        self._check_gradient_consistency(model)

    def test_compiled_dpa45_gradients_match_uncompiled(self) -> None:
        """The DPA4.5 descriptor options keep compiled force-loss gradients exact.

        The measured density floor, per-block cutoffs and mixing depths, a
        rising degree schedule, the read-out norm and natural parity all enter
        the traced training graph.
        """
        model = copy.deepcopy(_MODEL_DPA4)
        model["descriptor"].update(
            {
                "rcut": [3.0, 4.0],
                "l_schedule": [1, 2],
                "mixing_layers": [1, 2],
                "density_floor": 8.0,
                "readout_norm": True,
                "parity": True,
                "so3_readout": "mlp",
                "precision": "float64",
                "use_amp": False,
            }
        )
        model["fitting_net"]["precision"] = "float64"
        self._check_gradient_consistency(model)

    def _check_gradient_consistency(self, model: dict | None = None) -> None:
        """Compare compiled and eager loss graphs from identical parameters."""
        from deepmd.pt_expt.train.training import (
            _CompiledModel,
        )

        config_uc = _make_config(self.data_dir, numb_steps=1)
        if model is not None:
            config_uc["model"] = copy.deepcopy(model)
        config_uc = update_deepmd_input(config_uc, warning=False)
        config_uc = normalize(config_uc)

        config_c = _make_config(self.data_dir, numb_steps=1)
        if model is not None:
            config_c["model"] = copy.deepcopy(model)
        config_c["training"]["enable_compile"] = True
        config_c = update_deepmd_input(config_c, warning=False)
        config_c = normalize(config_c)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_grad_consistency_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer_uc = get_trainer(config_uc)
                trainer_c = get_trainer(config_c)
                compiled_model = trainer_c.wrapper.model["Default"]
                self.assertIsInstance(compiled_model, _CompiledModel)

                # Match weights
                compiled_model.original_model.load_state_dict(
                    trainer_uc.model.state_dict()
                )

                # Forward + backward through wrapper (includes loss)
                trainer_uc.optimizer.zero_grad(set_to_none=True)
                trainer_c.optimizer.zero_grad(set_to_none=True)

                input_dict, label_dict = trainer_uc.get_data(is_train=True)
                cur_lr = trainer_uc.scheduler.get_last_lr()[0]

                out_uc, loss_uc, _ = trainer_uc.wrapper(
                    **input_dict,
                    cur_lr=cur_lr,
                    label=label_dict,
                )
                out_c, loss_c, _ = trainer_c.wrapper(
                    **input_dict,
                    cur_lr=cur_lr,
                    label=label_dict,
                )
                _assert_compile_predictions_match(self, out_c, out_uc)
                torch.testing.assert_close(loss_c, loss_uc, **_COMPILE_TOL)
                loss_uc.backward()
                loss_c.backward()

                _assert_compile_grads_match(
                    self, compiled_model.original_model, trainer_uc.model
                )
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestEpochSchedule(unittest.TestCase):
    """Test the run length derived from training.numb_epoch."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir
        # data_0 holds a single system read one frame per batch, so one epoch
        # takes exactly one step per frame.
        cls.nframes = np.load(
            os.path.join(data_dir, "data_0", "set.000", "coord.npy")
        ).shape[0]

    def _num_steps_for(self, num_epoch: float) -> int:
        config = _make_config(self.data_dir)
        del config["training"]["numb_steps"]
        config["training"]["numb_epoch"] = num_epoch
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_epoch_")
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            return get_trainer(config).num_steps
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_num_steps_covers_requested_epochs(self) -> None:
        self.assertEqual(self._num_steps_for(1.0), self.nframes)
        self.assertEqual(self._num_steps_for(2.5), math.ceil(2.5 * self.nframes))


class TestGetData(unittest.TestCase):
    """Test the batch data conversion in Trainer.get_data."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def test_batch_shapes(self) -> None:
        """Verify input/label shapes from get_data."""
        config = _make_config(self.data_dir, numb_steps=5)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_getdata_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer = get_trainer(config)
                input_dict, label_dict = trainer.get_data(is_train=True)

                # A batch is plain data: the wrapper marks the coordinates
                # for the force computation inside its forward.
                self.assertIsInstance(input_dict["coord"], torch.Tensor)
                self.assertFalse(input_dict["coord"].requires_grad)

                # atype should be an integer tensor
                self.assertIsInstance(input_dict["atype"], torch.Tensor)

                # force label should be a tensor
                if "force" in label_dict:
                    self.assertIsInstance(label_dict["force"], torch.Tensor)

                # energy label should exist
                self.assertIn("energy", label_dict)
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("has_valid_frame", [False, True])
def test_replicated_numpy_filter_reads_a_complete_local_pass(
    tmp_path: Path,
    world_size: int,
    has_valid_frame: bool,
) -> None:
    """A replicated NumPy reader scans both frames independently of rank count."""
    set_dir = tmp_path / "set.000"
    set_dir.mkdir()
    np.savetxt(tmp_path / "type.raw", [0, 1], fmt="%d")
    np.save(
        set_dir / "coord.npy",
        np.array(
            [
                [0.0, 0.0, 0.0, distance, 0.0, 0.0]
                for distance in (0.1, 2.0 if has_valid_frame else 0.2)
            ]
        ),
    )
    np.save(set_dir / "box.npy", np.tile((6.0 * np.eye(3)).reshape(1, 9), (2, 1)))
    data = DeepmdDataSystem(
        [str(tmp_path)], batch_size=1, test_size=1, type_map=["O", "H"]
    )
    data.add_data_requirements(
        [DataRequirementItem("pair_margin", 1, default=0.5, source_policy="derived")]
    )
    trainer = training_module.Trainer.__new__(training_module.Trainer)
    trainer.multi_task = False
    trainer.world_size = world_size
    trainer.training_data_by_task = {"Default": data}
    trainer.pair_filter_enabled_by_task = {"Default": True}
    with (
        patch("deepmd.utils.data.dp_random.shuffle"),
        patch.object(data, "get_batch", wraps=data.get_batch) as get_batch,
    ):
        if has_valid_frame:
            _, labels = trainer.get_data(is_train=True)
            assert float(labels["pair_margin"].reshape(-1)[0]) >= 1.0
        else:
            with pytest.raises(RuntimeError, match="2 consecutive batches"):
                trainer.get_data(is_train=True)
        assert get_batch.call_count == 2


class TestMinPairDistFilter(unittest.TestCase):
    """`training_data.min_pair_dist` drops too-close frames from training."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def _trainer(
        self, min_pair_dist: float, model: dict | None = None
    ) -> "training_module.Trainer":
        config = _make_config(self.data_dir, numb_steps=5)
        if model is not None:
            config["model"] = copy.deepcopy(model)
        config["training"]["training_data"]["batch_size"] = 8
        config["training"]["training_data"]["min_pair_dist"] = min_pair_dist
        config = normalize(update_deepmd_input(config, warning=False))
        return get_trainer(config)

    def _run(self, body: Callable[[], None]) -> None:
        tmpdir = tempfile.mkdtemp(prefix="pt_expt_min_pair_dist_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            body()
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_frames_below_the_threshold_are_dropped(self) -> None:
        def body() -> None:
            # A frame that clears the filter radius carries a margin it
            # reaches rather than its minimum, so the distances that set a
            # splitting threshold are measured on the geometry itself.
            probe = self._trainer(1.0e-3)
            input_dict, label_dict = probe.get_data(is_train=True)
            self.assertEqual(label_dict["pair_margin"].numel(), 8)
            distances = compute_min_pair_margin_batch(
                input_dict["coord"].detach().cpu().numpy(),
                input_dict["box"].detach().cpu().numpy(),
                input_dict["atype"].detach().cpu().numpy(),
                pair_half_thresholds(1.0, 8),
            )
            threshold = float(np.median(distances))
            self.assertTrue((distances < threshold).any())

            trainer = self._trainer(threshold)
            sizes = []
            for _ in range(6):
                input_dict, label_dict = trainer.get_data(is_train=True)
                kept = label_dict["pair_margin"].reshape(-1)
                self.assertTrue((kept >= 1.0).all())
                self.assertEqual(input_dict["coord"].shape[0], kept.numel())
                self.assertEqual(label_dict["energy"].shape[0], kept.numel())
                sizes.append(kept.numel())
            self.assertTrue(all(size >= 1 for size in sizes))
            self.assertLess(min(sizes), 8)
            # Validation batches are never filtered.
            _, valid_label = trainer.get_data(is_train=False)
            self.assertNotIn("pair_margin", valid_label)

        self._run(body)

    def test_a_dataset_without_valid_frames_is_reported(self) -> None:
        def body() -> None:
            # The statistics see the filtered frames, so they fail first.
            with self.assertRaisesRegex(RuntimeError, "beyond the filter radius"):
                self._trainer(100.0)
            # Raising the registered filter radius past every pair empties
            # every batch, which the training loop reports after one epoch of
            # retries.
            trainer = self._trainer(1.0e-3)
            trainer.training_data_by_task[
                training_module.DEFAULT_TASK_KEY
            ].add_data_requirements(
                [
                    DataRequirementItem(
                        "pair_margin",
                        ndof=1,
                        default=100.0,
                        source_policy="derived",
                    )
                ]
            )
            with self.assertRaisesRegex(RuntimeError, "consecutive batches"):
                trainer.get_data(is_train=True)

        self._run(body)

    def test_training_runs_on_the_filtered_batches(self) -> None:
        def body() -> None:
            trainer = self._trainer(0.9)
            trainer.run()
            self.assertTrue(os.path.exists("lcurve.out"))

        self._run(body)

    def test_a_bridged_model_is_filtered_only_when_asked(self) -> None:
        """A bridged model implies no frame filter; the dataset section owns it.

        The contact clamp records the shortest contacts of the training data
        and the analytical term repels the closer pairs, so no radius is
        taken from the model: a bridged model without ``min_pair_dist``
        trains on every frame, and with it filters at that distance like any
        other model.
        """
        bridged = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 8,
                "seed": 1,
            },
            "fitting_net": {"neuron": [16, 16], "seed": 1},
            "bridging_method": "zbl",
            "data_stat_nbatch": 1,
        }

        def body() -> None:
            _, unfiltered = self._trainer(0.0, bridged).get_data(is_train=True)
            self.assertNotIn("pair_margin", unfiltered)
            _, filtered = self._trainer(0.9, bridged).get_data(is_train=True)
            self.assertIn("pair_margin", filtered)

        self._run(body)


class TestAdditionalDataRequirement(unittest.TestCase):
    """Cover both branches of fparam handling in get_additional_data_requirement.

    Regression guard for the bug where pt_expt hard-coded ``default=0.0`` for
    fparam, ignoring the model's ``default_fparam``.  When the dataset has no
    ``fparam.npy``, that caused the data system to feed zeros to the fitting
    net while pt fed the model default — producing a constant DC offset
    (e.g. ``[0, -100]`` after fparam normalisation) that slowed training.
    """

    def test_has_default_fparam(self) -> None:
        """has_default_fparam==True: must=False and default broadcasts the model value."""
        from deepmd.pt_expt.train.training import (
            get_additional_data_requirement,
        )

        class _M:
            def get_dim_fparam(self) -> int:
                return 2

            def get_dim_aparam(self) -> int:
                return 0

            def has_default_fparam(self) -> bool:
                return True

            def get_default_fparam(self) -> list[float]:
                return [0.0, 1.0]

            def has_spin(self) -> bool:
                return False

            def has_chg_spin_ebd(self) -> bool:
                return False

        reqs = get_additional_data_requirement(_M())
        self.assertEqual(len(reqs), 1)
        fparam_req = reqs[0]
        self.assertEqual(fparam_req.key, "fparam")
        self.assertEqual(fparam_req.ndof, 2)
        self.assertFalse(fparam_req.must)
        self.assertEqual(fparam_req.source_policy, "default")
        # default is the model's default_fparam, not 0.0
        self.assertNotIsInstance(fparam_req.default, float)
        import numpy as np

        np.testing.assert_array_equal(np.asarray(fparam_req.default), [0.0, 1.0])

    def test_no_default_fparam(self) -> None:
        """has_default_fparam==False: must=True (data file must exist) and default=0.0."""
        from deepmd.pt_expt.train.training import (
            get_additional_data_requirement,
        )

        class _M:
            def get_dim_fparam(self) -> int:
                return 2

            def get_dim_aparam(self) -> int:
                return 0

            def has_default_fparam(self) -> bool:
                return False

            def get_default_fparam(self) -> None:
                return None

            def has_spin(self) -> bool:
                return False

            def has_chg_spin_ebd(self) -> bool:
                return False

        reqs = get_additional_data_requirement(_M())
        self.assertEqual(len(reqs), 1)
        fparam_req = reqs[0]
        self.assertEqual(fparam_req.key, "fparam")
        self.assertTrue(fparam_req.must)
        self.assertEqual(fparam_req.default, 0.0)
        self.assertEqual(fparam_req.source_policy, "tracked")


class TestRestart(unittest.TestCase):
    """Test restart and init_model resume paths."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def _train_and_get_ckpt(self, config: dict, tmpdir: str) -> str:
        """Train and return the path to the final checkpoint."""
        trainer = get_trainer(config)
        trainer.run()
        # find the latest checkpoint symlink
        ckpt = os.path.join(tmpdir, "model.ckpt.pt")
        self.assertTrue(os.path.exists(ckpt), "Checkpoint not created")
        return ckpt

    def test_disable_graph_lower_persists_across_restart(self) -> None:
        """The documented training opt-out survives a REAL save/restart.

        Regression (OutisLi review): ``disable_graph_lower()`` flipped only
        a plain python bool, which a checkpoint restart silently reset --
        the fresh model is rebuilt from config before ``load_state_dict``,
        and neither the state-dict keys nor ``_extra_state.model_params``
        carried the choice; on a binding-sel system the route-only switch
        changed the training equation (energy by ~0.6) without warning.
        The knob now lives in a persistent descriptor buffer
        (``graph_lower_disabled``), so every state_dict round-trips it and
        ``uses_graph_lower()`` re-syncs from the restored buffer.
        """
        tmpdir = tempfile.mkdtemp(prefix="pt_expt_hatch_restart_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                config = _make_config(self.data_dir, numb_steps=1)
                config["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
                config = update_deepmd_input(config, warning=False)
                config = normalize(config)
                trainer = get_trainer(config)
                desc = trainer.model.atomic_model.descriptor
                self.assertTrue(desc.uses_graph_lower())
                desc.disable_graph_lower()
                self.assertFalse(desc.uses_graph_lower())
                trainer.run()

                ckpt_path = os.path.join(tmpdir, "model.ckpt.pt")
                self.assertTrue(os.path.exists(ckpt_path))

                config2 = _make_config(self.data_dir, numb_steps=2)
                config2["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
                config2 = update_deepmd_input(config2, warning=False)
                config2 = normalize(config2)
                trainer2 = get_trainer(config2, restart_model=ckpt_path)
                desc2 = trainer2.model.atomic_model.descriptor
                self.assertFalse(
                    desc2.uses_graph_lower(),
                    "disable_graph_lower() must survive a checkpoint restart "
                    "(route-only silent flip changes the training equation)",
                )
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_restart(self) -> None:
        """Train 5 steps, restart from checkpoint, train 5 more."""
        tmpdir = tempfile.mkdtemp(prefix="pt_expt_restart_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                # Phase 1: train 5 steps
                config = _make_config(self.data_dir, numb_steps=5)
                config = update_deepmd_input(config, warning=False)
                config = normalize(config)
                ckpt_path = self._train_and_get_ckpt(config, tmpdir)

                # Phase 2: restart from checkpoint, train to step 10
                config2 = _make_config(self.data_dir, numb_steps=10)
                config2 = update_deepmd_input(config2, warning=False)
                config2 = normalize(config2)
                trainer2 = get_trainer(config2, restart_model=ckpt_path)

                # start_step should be restored
                self.assertEqual(trainer2.start_step, 5)

                # LR should match the schedule at the resumed step,
                # not double-count start_step.
                expected_lr = trainer2.lr_schedule.value(trainer2.start_step)
                actual_lr = trainer2.scheduler.get_last_lr()[0]
                self.assertAlmostEqual(
                    actual_lr,
                    expected_lr,
                    places=10,
                    msg=f"LR after restart should be lr_schedule({trainer2.start_step})"
                    f"={expected_lr}, got {actual_lr}",
                )

                trainer2.run()

                # lcurve should have entries appended (restart opens in append mode)
                with open(os.path.join(tmpdir, "lcurve.out")) as f:
                    lines = [l for l in f.readlines() if not l.startswith("#")]
                self.assertGreater(len(lines), 0, "lcurve.out is empty after restart")
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_init_model(self) -> None:
        """Train 5 steps, init_model from checkpoint (reset step), train 5 more."""
        tmpdir = tempfile.mkdtemp(prefix="pt_expt_init_model_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                # Phase 1: train 5 steps
                config = _make_config(self.data_dir, numb_steps=5)
                config = update_deepmd_input(config, warning=False)
                config = normalize(config)
                ckpt_path = self._train_and_get_ckpt(config, tmpdir)

                # Phase 2: init_model — weights loaded but step reset to 0
                config2 = _make_config(self.data_dir, numb_steps=5)
                config2 = update_deepmd_input(config2, warning=False)
                config2 = normalize(config2)
                trainer2 = get_trainer(config2, init_model=ckpt_path)

                # init_model resets step to 0
                self.assertEqual(trainer2.start_step, 0)
                trainer2.run()

                with open(os.path.join(tmpdir, "lcurve.out")) as f:
                    lines = [l for l in f.readlines() if not l.startswith("#")]
                self.assertGreater(
                    len(lines), 0, "lcurve.out is empty after init_model"
                )
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @REQUIRES_SUPPORTED_COMPILE
    def test_restart_from_compiled_checkpoint(self) -> None:
        """Train WITH compile enabled, restart from the compiled checkpoint.

        Regression test for the state-dict key mismatch bug: save_checkpoint
        previously saved _CompiledModel keys ("original_model.*"), which made
        load_state_dict fail on restart because a fresh ModelWrapper expects
        plain model keys ("model.Default.*").
        """
        from deepmd.pt_expt.train.training import (
            _CompiledModel,
        )

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_compiled_restart_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                # Phase 1: train 5 steps WITH compile enabled.
                # Do NOT use _train_and_get_ckpt here — we need the trainer
                # object to assert that compilation actually happened.
                # Without this check the test is vacuous: if torch.compile
                # silently falls back to eager the checkpoint keys are already
                # plain and the bug path is never exercised.
                config = _make_config(self.data_dir, numb_steps=5)
                config["training"]["enable_compile"] = True
                config = update_deepmd_input(config, warning=False)
                config = normalize(config)
                trainer1 = get_trainer(config)
                self.assertIsInstance(
                    trainer1.wrapper.model["Default"],
                    _CompiledModel,
                    "Phase-1 trainer did not produce a _CompiledModel; "
                    "torch.compile may have silently fallen back to eager — "
                    "the bug path is not exercised.",
                )
                trainer1.run()

                ckpt_path = os.path.join(tmpdir, "model.ckpt.pt")
                self.assertTrue(os.path.exists(ckpt_path), "Checkpoint not created")

                # Primary assertion: the checkpoint must NOT contain
                # "_CompiledModel wrapper" keys ("original_model.*").
                raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                ckpt_keys = list(raw["model"].keys())
                self.assertFalse(
                    any("original_model" in k for k in ckpt_keys),
                    f"Checkpoint has _CompiledModel wrapper keys — "
                    f"save_checkpoint must unwrap before serialising: "
                    f"{[k for k in ckpt_keys if 'original_model' in k]}",
                )

                # Secondary assertion: the saved state dict must load cleanly
                # into a fresh *uncompiled* ModelWrapper (strict=False so we
                # can distinguish unexpected vs missing keys clearly).
                config_nc = _make_config(self.data_dir, numb_steps=10)
                config_nc = update_deepmd_input(config_nc, warning=False)
                config_nc = normalize(config_nc)
                fresh = get_trainer(config_nc)
                missing, unexpected = fresh._unwrapped.load_state_dict(
                    raw["model"], strict=False
                )
                self.assertEqual(
                    unexpected,
                    [],
                    f"Unexpected keys when loading compiled ckpt into plain "
                    f"model (indicates _CompiledModel wrapper keys leaked): "
                    f"{unexpected}",
                )
                self.assertEqual(
                    missing,
                    [],
                    f"Missing keys when loading compiled ckpt into plain "
                    f"model: {missing}",
                )

                # Phase 2: restart from the compiled checkpoint
                config2 = _make_config(self.data_dir, numb_steps=10)
                config2["training"]["enable_compile"] = True
                config2 = update_deepmd_input(config2, warning=False)
                config2 = normalize(config2)
                trainer2 = get_trainer(config2, restart_model=ckpt_path)

                self.assertEqual(trainer2.start_step, 5)
                self.assertIsInstance(trainer2.wrapper.model["Default"], _CompiledModel)
                trainer2.run()

                with open(os.path.join(tmpdir, "lcurve.out")) as f:
                    lines = [ln for ln in f.readlines() if not ln.startswith("#")]
                self.assertGreater(len(lines), 0)
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @REQUIRES_SUPPORTED_COMPILE
    def test_restart_with_compile(self) -> None:
        """Train uncompiled, restart with compile enabled."""
        from deepmd.pt_expt.train.training import (
            _CompiledModel,
        )

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_restart_compile_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                # Phase 1: train 5 steps without compile
                config = _make_config(self.data_dir, numb_steps=5)
                config = update_deepmd_input(config, warning=False)
                config = normalize(config)
                ckpt_path = self._train_and_get_ckpt(config, tmpdir)

                # Phase 2: restart with compile enabled
                config2 = _make_config(self.data_dir, numb_steps=10)
                config2["training"]["enable_compile"] = True
                config2 = update_deepmd_input(config2, warning=False)
                config2 = normalize(config2)
                trainer2 = get_trainer(config2, restart_model=ckpt_path)

                self.assertEqual(trainer2.start_step, 5)
                self.assertIsInstance(trainer2.wrapper.model["Default"], _CompiledModel)
                trainer2.run()

                with open(os.path.join(tmpdir, "lcurve.out")) as f:
                    lines = [l for l in f.readlines() if not l.startswith("#")]
                self.assertGreater(len(lines), 0)
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _make_dpa3_config(data_dir: str, numb_steps: int = 5) -> dict:
    """Build a minimal DPA3 config dict pointing at *data_dir*."""
    config = {
        "model": {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa3",
                "repflow": {
                    "n_dim": 8,
                    "e_dim": 4,
                    "a_dim": 4,
                    "nlayers": 2,
                    "e_rcut": 3.0,
                    "e_rcut_smth": 0.5,
                    "e_sel": 18,
                    "a_rcut": 2.5,
                    "a_rcut_smth": 0.5,
                    "a_sel": 10,
                    "axis_neuron": 4,
                    "fix_stat_std": 0.3,
                },
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [8, 8],
                "resnet_dt": True,
                "seed": 1,
            },
            "data_stat_nbatch": 1,
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_f": 1000,
            "limit_pref_f": 1,
            "start_pref_v": 0,
            "limit_pref_v": 0,
        },
        "training": {
            "training_data": {
                "systems": [
                    os.path.join(data_dir, "data_0"),
                ],
                "batch_size": 1,
            },
            "validation_data": {
                "systems": [
                    os.path.join(data_dir, "data_3"),
                ],
                "batch_size": 1,
                "numb_btch": 1,
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 5,
            "save_freq": numb_steps,
        },
    }
    return config


class TestTrainingDPA3(unittest.TestCase):
    """Smoke test for the pt_expt training loop with DPA3 descriptor."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def test_get_model(self) -> None:
        """Test that get_model constructs a DPA3 model from config."""
        config = _make_dpa3_config(self.data_dir)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        model = get_model(config["model"])
        self.assertIsInstance(model, torch.nn.Module)
        nparams = sum(p.numel() for p in model.parameters())
        self.assertGreater(nparams, 0)

    def test_training_loop(self) -> None:
        """Run a few DPA3 training steps and verify outputs."""
        config = _make_dpa3_config(self.data_dir, numb_steps=5)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_dpa3_train_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer = get_trainer(config)
                trainer.run()

                lcurve_path = os.path.join(tmpdir, "lcurve.out")
                self.assertTrue(os.path.exists(lcurve_path), "lcurve.out not created")

                with open(lcurve_path) as f:
                    lines = [l for l in f.readlines() if not l.startswith("#")]
                self.assertGreater(len(lines), 0, "lcurve.out is empty")

                ckpt_files = [f for f in os.listdir(tmpdir) if f.endswith(".pt")]
                self.assertGreater(len(ckpt_files), 0, "No checkpoint files saved")
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestCompiledVaryingNframesWithParams(unittest.TestCase):
    """Compiled training with varying ``nframes`` + ``nall`` + fparam/aparam.

    Exercises the compiled forward path under all three kinds of shape
    variation simultaneously:

    * Different systems have different atom counts -> varying ``nloc`` / ``nall``.
    * Per-system ``batch_size: [2, 3]`` -> varying ``nframes`` (2 vs 3).
    * Both ``fparam`` (per-frame) and ``aparam`` (per-atom) labels are
      provided, covering the ``dim_fparam`` / ``dim_aparam`` > 0 branches
      inside ``forward_lower``.

    The chosen values (``nframes`` in {2, 3}, ``numb_fparam=2``,
    ``numb_aparam=3``) are deliberately chosen so the runtime ``nframes``
    collides with the per-frame / per-atom feature dims — this is the
    exact pattern that previously caused PyTorch's symbolic tracer to
    specialise the batch dim (see _trace_and_compile in training.py).

    ``dp_random.choice`` is mocked to alternate between the two systems
    so both are guaranteed to be sampled across ``nsteps``.
    """

    NFPARAM = 2
    NAPARAM = 3

    @classmethod
    def setUpClass(cls) -> None:
        # Reuse the data-dir helper from the multitask gradient tests so we
        # don't duplicate the npy/raw layout boilerplate.
        from .test_multitask import (
            _generate_random_data_dir,
        )

        cls.tmpdir = tempfile.mkdtemp(prefix="pt_expt_varying_params_data_")
        cls.sys0 = os.path.join(cls.tmpdir, "sys0_8atoms")
        cls.sys1 = os.path.join(cls.tmpdir, "sys1_4atoms")
        # Atom types alternate 0/1 to match the ["O", "H"] type_map below.
        _generate_random_data_dir(
            cls.sys0,
            atom_types=[i % 2 for i in range(8)],
            nframes=4,
            seed=42,
            nfparam=cls.NFPARAM,
            naparam=cls.NAPARAM,
        )
        _generate_random_data_dir(
            cls.sys1,
            atom_types=[i % 2 for i in range(4)],
            nframes=4,
            seed=137,
            nfparam=cls.NFPARAM,
            naparam=cls.NAPARAM,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _make_config(self, enable_compile: bool) -> dict:
        config = {
            "model": {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [6, 12],
                    "rcut_smth": 0.50,
                    "rcut": 3.00,
                    "neuron": [8, 16],
                    "resnet_dt": False,
                    "axis_neuron": 4,
                    "type_one_side": True,
                    "seed": 1,
                },
                "fitting_net": {
                    "neuron": [16, 16],
                    "resnet_dt": True,
                    "numb_fparam": self.NFPARAM,
                    "numb_aparam": self.NAPARAM,
                    "seed": 1,
                },
                "data_stat_nbatch": 1,
            },
            "learning_rate": {
                "type": "exp",
                "decay_steps": 500,
                "start_lr": 0.001,
                "stop_lr": 3.51e-8,
            },
            "loss": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1,
                "start_pref_f": 1000,
                "limit_pref_f": 1,
                "start_pref_v": 0,
                "limit_pref_v": 0,
            },
            "training": {
                "training_data": {
                    "systems": [self.sys0, self.sys1],
                    # Per-system batch sizes: sys0 gets nframes=2, sys1 gets nframes=3.
                    # Combined with sys0=8 atoms / sys1=4 atoms this guarantees
                    # both `nframes` and `nall` vary across steps.
                    "batch_size": [2, 3],
                },
                "validation_data": {
                    "systems": [self.sys0],
                    "batch_size": 1,
                    "numb_btch": 1,
                },
                "numb_steps": 6,
                "seed": 10,
                "disp_file": "lcurve.out",
                "disp_freq": 100,
                "save_freq": 100,
            },
        }
        if enable_compile:
            config["training"]["enable_compile"] = True
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        return config

    def _run_steps(self, enable_compile: bool, nsteps: int = 6) -> None:
        from deepmd.utils import data_system as _data_system

        config = self._make_config(enable_compile=enable_compile)
        sys_sequence = [i % 2 for i in range(nsteps)]

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_varying_params_run_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer = get_trainer(config)
                if enable_compile:
                    from deepmd.pt_expt.train.training import (
                        _CompiledModel,
                    )

                    self.assertIsInstance(
                        trainer.wrapper.model["Default"], _CompiledModel
                    )

                trainer.wrapper.train()
                seen_nframes = set()
                seen_nall = set()
                with patch.object(
                    _data_system.dp_random,
                    "choice",
                    side_effect=sys_sequence,
                ):
                    for _ in range(nsteps):
                        trainer.optimizer.zero_grad(set_to_none=True)
                        inp, lab = trainer.get_data(is_train=True)
                        seen_nframes.add(int(inp["coord"].shape[0]))
                        seen_nall.add(int(inp["atype"].shape[1]))
                        # fparam/aparam must be present in every batch
                        self.assertIn("fparam", inp)
                        self.assertIn("aparam", inp)
                        lr = trainer.scheduler.get_last_lr()[0]
                        _, loss, _ = trainer.wrapper(**inp, cur_lr=lr, label=lab)
                        loss.backward()
                        trainer.optimizer.step()
                        self.assertFalse(torch.isnan(loss), "loss is NaN")
                        self.assertFalse(torch.isinf(loss), "loss is Inf")

                # The two systems differ in both batch-size-auto and natoms,
                # so both nframes and nloc should have varied across steps.
                self.assertGreater(
                    len(seen_nframes),
                    1,
                    msg=f"nframes did not vary across steps: {seen_nframes}",
                )
                self.assertGreater(
                    len(seen_nall),
                    1,
                    msg=f"nloc did not vary across steps: {seen_nall}",
                )
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @REQUIRES_SUPPORTED_COMPILE
    def test_compiled(self) -> None:
        """Compiled training with varying nframes + fparam/aparam."""
        self._run_steps(enable_compile=True)

    def test_uncompiled(self) -> None:
        """Baseline: same config, uncompiled, should also succeed."""
        self._run_steps(enable_compile=False)


def _create_small_system(
    path: str, natoms_o: int = 2, natoms_h: int = 4, nframes: int = 10
) -> None:
    """Create a minimal deepmd data system with few atoms."""
    import numpy as np

    natoms = natoms_o + natoms_h
    set_dir = os.path.join(path, "set.000")
    os.makedirs(set_dir, exist_ok=True)

    with open(os.path.join(path, "type.raw"), "w") as f:
        for _ in range(natoms_o):
            f.write("0\n")
        for _ in range(natoms_h):
            f.write("1\n")
    with open(os.path.join(path, "type_map.raw"), "w") as f:
        f.write("O\nH\n")

    rng = np.random.default_rng(42)
    box_len = 5.0
    box = np.zeros((nframes, 9), dtype=np.float32)
    box[:, 0] = box_len
    box[:, 4] = box_len
    box[:, 8] = box_len
    coord = rng.uniform(0, box_len, size=(nframes, natoms * 3)).astype(np.float32)
    energy = rng.normal(-100, 10, size=(nframes,)).astype(np.float32)
    force = rng.normal(0, 1, size=(nframes, natoms * 3)).astype(np.float32)
    virial = rng.normal(0, 1, size=(nframes, 9)).astype(np.float32)
    np.save(os.path.join(set_dir, "coord.npy"), coord)
    np.save(os.path.join(set_dir, "force.npy"), force)
    np.save(os.path.join(set_dir, "energy.npy"), energy)
    np.save(os.path.join(set_dir, "box.npy"), box)
    np.save(os.path.join(set_dir, "virial.npy"), virial)


@REQUIRES_SUPPORTED_COMPILE
class TestCompiledVaryingNatoms(unittest.TestCase):
    """Test compiled training with systems of different atom counts.

    Uses the 192-atom ``data_0`` alongside a synthetic 6-atom system so that
    different ``nloc`` / ``nall`` appear across steps, exercising the
    dynamic-shape compile path.

    ``dp_random.choice`` is mocked to alternate [0, 1, 0, 1, ...] so that
    both systems are guaranteed to be sampled.

    ``batch_size: "auto"`` assigns different batch sizes per system (based
    on atom count), so both ``nframes`` and ``natoms`` vary across steps.
    """

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir
        cls.small_data_dir = tempfile.mkdtemp(prefix="pt_expt_small_data_")
        _create_small_system(cls.small_data_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.small_data_dir, ignore_errors=True)

    def _make_varying_config(
        self,
        enable_compile: bool,
        descriptor: dict | None = None,
        neighbor_graph_method: str | None = None,
    ) -> dict:
        """Config with two systems of different natoms and auto batch size.

        ``descriptor`` overrides the default se_e2_a descriptor when given.
        """
        config = _make_config(self.data_dir)
        if neighbor_graph_method is not None:
            config["training"]["neighbor_graph_method"] = neighbor_graph_method
        config["training"]["training_data"]["systems"].append(self.small_data_dir)
        config["training"]["training_data"]["batch_size"] = "auto"
        # enable virial in loss so the model returns it (virial.npy exists in
        # both systems), exercising the compiled virial passthrough on each step
        config["loss"]["start_pref_v"] = 1.0
        config["loss"]["limit_pref_v"] = 1.0
        if descriptor is not None:
            config["model"]["descriptor"] = descriptor
        if enable_compile:
            config["training"]["enable_compile"] = True
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        return config

    def _check_varying_natoms(
        self,
        descriptor: dict | None = None,
        *,
        neighbor_graph_method: str | None = None,
    ) -> None:
        """Per-step compiled-vs-uncompiled comparison for the given descriptor.

        The loss config has ``start_pref_f=1000`` and ``start_pref_v=1.0``,
        so ``loss.backward()`` propagates through ``F = -dE/dr`` (computed
        via ``autograd.grad(..., create_graph=True)``); the per-parameter
        grad comparison therefore exercises the second-order derivative
        ``d^2 E / (dr d theta)`` on each step at each system size.

        Verifies multi-step training-trajectory equivalence: weights are
        synced once at the start, then both trainers step their own Adam
        states forward.  All assertions use the strict
        ``atol=rtol=1e-10`` tolerance; if a descriptor's compiled path
        cannot meet that on float64 the descriptor has a real numerical
        problem (see the DPA1 limitation note where this happened).

        Graph-eligible descriptors (dpa1 ``attn_layer==0``) compile the GRAPH
        lower (``forward_common_lower_graph``) so the compiled path matches the
        eager carry-all graph default-flip; non-eligible descriptors
        (se_e2_a / dpa2 / dpa3) compile the dense ``forward_lower``.
        """
        from deepmd.pt_expt.train.training import (
            _CompiledModel,
        )

        nsteps = 4
        # Alternate between system 0 (192 atoms) and system 1 (6 atoms)
        sys_sequence = [i % 2 for i in range(nsteps)]

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_varying_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer_uc = get_trainer(
                    self._make_varying_config(False, descriptor, neighbor_graph_method)
                )
                trainer_c = get_trainer(
                    self._make_varying_config(True, descriptor, neighbor_graph_method)
                )
                compiled_model = trainer_c.wrapper.model["Default"]
                self.assertIsInstance(compiled_model, _CompiledModel)
                self.assertEqual(compiled_model._compiled_lower_by_mode, {})

                # Sync weights so predictions can be compared exactly
                compiled_model.original_model.load_state_dict(
                    trainer_uc.model.state_dict()
                )
                trainer_uc.wrapper.train()
                trainer_c.wrapper.train()

                with patch(
                    "deepmd.utils.data_system.dp_random.choice",
                    side_effect=sys_sequence,
                ):
                    for step in range(nsteps):
                        trainer_uc.optimizer.zero_grad(set_to_none=True)
                        trainer_c.optimizer.zero_grad(set_to_none=True)

                        # Single shared batch; mock yields one value per call
                        inp, lab = trainer_uc.get_data(is_train=True)
                        lr = trainer_uc.scheduler.get_last_lr()[0]

                        out_uc, loss_uc, _ = trainer_uc.wrapper(
                            **inp, cur_lr=lr, label=lab
                        )
                        out_c, loss_c, _ = trainer_c.wrapper(
                            **inp, cur_lr=lr, label=lab
                        )
                        self.assertIn(True, compiled_model._compiled_lower_by_mode)
                        self.assertTrue(torch.isfinite(loss_c))

                        ctx = f"step={step} "
                        _assert_compile_predictions_match(self, out_c, out_uc, ctx=ctx)
                        torch.testing.assert_close(
                            loss_c,
                            loss_uc,
                            **_COMPILE_TOL,
                            msg=f"{ctx}loss mismatch",
                        )

                        loss_uc.backward()
                        loss_c.backward()
                        _assert_compile_grads_match(
                            self,
                            compiled_model.original_model,
                            trainer_uc.model,
                            ctx=ctx,
                        )

                        trainer_uc._optimizer_step()
                        trainer_c._optimizer_step()
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_compiled_matches_uncompiled_varying_natoms_se_e2_a(self) -> None:
        """se_e2_a: compiled vs uncompiled match across varying nframes/natoms."""
        self._check_varying_natoms()  # uses default se_e2_a from _make_config

    def test_compiled_matches_uncompiled_varying_natoms_dpa2(self) -> None:
        """DPA2: compiled vs uncompiled match across varying nframes/natoms.

        Exercises the DPA2 repinit + repformers stack; matches at machine
        epsilon (~1e-12) on float64 just like se_e2_a.
        """
        self._check_varying_natoms(_DESCRIPTOR_DPA2)

    def test_compiled_matches_uncompiled_varying_natoms_dpa3(self) -> None:
        """DPA3: compiled vs uncompiled match across varying nframes/natoms.

        Exercises a non-trivial multi-layer repflow descriptor; matches at
        machine epsilon (~1e-12) on float64 just like se_e2_a.
        """
        self._check_varying_natoms(_DESCRIPTOR_DPA3)

    def test_compiled_matches_uncompiled_varying_natoms_dpa1_no_attn(self) -> None:
        """DPA1 (attn_layer=0): compiled vs uncompiled match (GRAPH lower).

        The pt_expt eager default for dpa1(attn_layer=0) is the carry-all GRAPH
        forward, and the compiled path now compiles the matching GRAPH lower
        (``forward_common_lower_graph``) -- so eager==compiled and the
        multi-step varying-natoms trajectory (predictions + per-parameter grads
        + loss) agrees to the strict ``atol=rtol=1e-10`` tolerance.

        DPA1 with attention layers is intentionally not covered: the
        compiled se_atten path is hardware-sensitive on multi-threaded
        CPUs (parallel reduction order diverges from eager above the
        1e-10 tolerance).  ``_compile_model`` warns the user instead.
        """
        self._check_varying_natoms(
            _DESCRIPTOR_DPA1_NO_ATTN, neighbor_graph_method="dense"
        )

    def test_compile_warns_dpa1_with_attention(self) -> None:
        """DPA1 (attn_layer>0) under compile must emit a warning.

        Compiled se_atten attention is numerically hardware-sensitive;
        the trainer should warn at compile time but still proceed.
        """
        descriptor = {
            "type": "dpa1",
            "sel": 12,
            "rcut_smth": 0.50,
            "rcut": 3.00,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "attn_layer": 2,
            "precision": "float64",
            "seed": 1,
        }
        config = self._make_varying_config(enable_compile=True, descriptor=descriptor)
        with self.assertLogs("deepmd", level="WARNING") as cm:
            trainer = get_trainer(config)
        self.assertTrue(
            any("attention layer" in msg for msg in cm.output),
            f"expected attention-layer warning, got: {cm.output}",
        )
        # Also confirm the compiled model was actually built (warning is
        # not a rejection).
        from deepmd.pt_expt.train.training import (
            _CompiledModel,
        )

        self.assertIsInstance(trainer.wrapper.model["Default"], _CompiledModel)


@REQUIRES_SUPPORTED_COMPILE
class TestCompiledSharedFittingDifferentDescriptor(unittest.TestCase):
    """Regression test: shared fitting with different descriptors gets distinct compiled graphs.

    Before the fix, ``_get_model_structure_key`` returned the id of the first
    fitting-net child without including the descriptor.  Two tasks sharing a
    fitting net but using different descriptors (different rcut / sel, which
    bake different smooth-cutoff constants into the traced graph) received the
    same structure key — task_2 silently reused task_1's compiled graph and
    produced wrong predictions.

    The fix includes ``id(descriptor)`` in the key so each task with a
    distinct descriptor gets its own compiled graph.
    """

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def _make_config(self, enable_compile: bool) -> tuple[dict, object]:
        """Multi-task config: shared fitting_net, DIFFERENT descriptors per task."""
        from deepmd.pt_expt.utils.multi_task import (
            preprocess_shared_params,
        )

        data_dir_0 = os.path.join(self.data_dir, "data_0")
        config = {
            "model": {
                "shared_dict": {
                    "my_type_map": ["O", "H"],
                    "my_fitting": {
                        "neuron": [16, 16],
                        "resnet_dt": True,
                        "seed": 1,
                        "dim_case_embd": 2,
                        "precision": "float64",
                    },
                },
                "model_dict": {
                    "model_1": {
                        "type_map": "my_type_map",
                        "descriptor": {
                            "type": "se_e2_a",
                            "sel": [6, 12],
                            "rcut_smth": 0.50,
                            "rcut": 3.00,
                            "neuron": [8, 16],
                            "resnet_dt": False,
                            "axis_neuron": 4,
                            "type_one_side": True,
                            "precision": "float64",
                            "seed": 1,
                        },
                        "fitting_net": "my_fitting",
                        "data_stat_nbatch": 1,
                    },
                    "model_2": {
                        "type_map": "my_type_map",
                        "descriptor": {
                            "type": "se_e2_a",
                            "sel": [4, 8],
                            "rcut_smth": 0.30,
                            "rcut": 2.50,
                            "neuron": [8, 16],
                            "resnet_dt": False,
                            "axis_neuron": 4,
                            "type_one_side": True,
                            "precision": "float64",
                            "seed": 2,
                        },
                        "fitting_net": "my_fitting",
                        "data_stat_nbatch": 1,
                    },
                },
            },
            "learning_rate": {
                "type": "exp",
                "decay_steps": 500,
                "start_lr": 0.001,
                "stop_lr": 3.51e-8,
            },
            "loss_dict": {
                "model_1": {
                    "type": "ener",
                    "start_pref_e": 0.02,
                    "limit_pref_e": 1,
                    "start_pref_f": 1000,
                    "limit_pref_f": 1,
                    "start_pref_v": 0,
                    "limit_pref_v": 0,
                },
                "model_2": {
                    "type": "ener",
                    "start_pref_e": 0.02,
                    "limit_pref_e": 1,
                    "start_pref_f": 1000,
                    "limit_pref_f": 1,
                    "start_pref_v": 0,
                    "limit_pref_v": 0,
                },
            },
            "training": {
                "model_prob": {"model_1": 0.5, "model_2": 0.5},
                "data_dict": {
                    "model_1": {
                        "stat_file": "./stat_files/model_1",
                        "training_data": {"systems": [data_dir_0], "batch_size": 1},
                        "validation_data": {
                            "systems": [data_dir_0],
                            "batch_size": 1,
                            "numb_btch": 1,
                        },
                    },
                    "model_2": {
                        "stat_file": "./stat_files/model_2",
                        "training_data": {"systems": [data_dir_0], "batch_size": 1},
                        "validation_data": {
                            "systems": [data_dir_0],
                            "batch_size": 1,
                            "numb_btch": 1,
                        },
                    },
                },
                "numb_steps": 1,
                "seed": 10,
                "disp_file": "lcurve.out",
                "disp_freq": 1,
                "save_freq": 1,
            },
        }
        if enable_compile:
            config["training"]["enable_compile"] = True
        config["model"], shared_links = preprocess_shared_params(config["model"])
        config = update_deepmd_input(config, warning=False)
        config = normalize(config, multi_task=True)
        return config, shared_links

    def test_compiled_matches_eager_per_task(self) -> None:
        """Compiled output for each task must match its own eager output.

        With different descriptors, tasks must get separate compiled graphs.
        Before the fix, task_2 reused task_1's compiled graph (rcut=3.0 baked
        in), yielding wrong predictions for task_2 (rcut=2.5).
        """
        from deepmd.pt_expt.train.training import (
            _CompiledModel,
            _get_model_structure_key,
        )

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_diff_desc_")
        try:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                config_uc, shared_links_uc = self._make_config(enable_compile=False)
                config_c, shared_links_c = self._make_config(enable_compile=True)

                trainer_uc = get_trainer(config_uc, shared_links=shared_links_uc)
                trainer_c = get_trainer(config_c, shared_links=shared_links_c)

                for mk in ("model_1", "model_2"):
                    self.assertIsInstance(
                        trainer_c.wrapper.model[mk],
                        _CompiledModel,
                        f"{mk} was not compiled",
                    )

                # Different descriptors → different structure keys → separate graphs.
                key_1 = _get_model_structure_key(
                    trainer_c.wrapper.model["model_1"].original_model
                )
                key_2 = _get_model_structure_key(
                    trainer_c.wrapper.model["model_2"].original_model
                )
                self.assertNotEqual(
                    key_1,
                    key_2,
                    "Tasks with different descriptors must get different structure keys",
                )

                # Sync weights so compiled and uncompiled start from the same state.
                for mk in ("model_1", "model_2"):
                    trainer_c.wrapper.model[mk].original_model.load_state_dict(
                        trainer_uc.wrapper.model[mk].state_dict()
                    )

                for mk in ("model_1", "model_2"):
                    inp_dict, label_dict = trainer_uc.get_data(
                        is_train=True, task_key=mk
                    )
                    cur_lr = trainer_uc.scheduler.get_last_lr()[0]

                    pred_uc, loss_uc, _ = trainer_uc.wrapper(
                        **inp_dict,
                        cur_lr=cur_lr,
                        label=label_dict,
                        task_key=mk,
                    )
                    pred_c, loss_c, _ = trainer_c.wrapper(
                        **inp_dict,
                        cur_lr=cur_lr,
                        label=label_dict,
                        task_key=mk,
                    )

                    for key in ("atom_energy", "energy", "force"):
                        torch.testing.assert_close(
                            pred_c[key],
                            pred_uc[key],
                            atol=1e-10,
                            rtol=1e-10,
                            msg=f"{mk}/{key}: compiled vs eager mismatch",
                        )
                    torch.testing.assert_close(
                        loss_c,
                        loss_uc,
                        atol=1e-10,
                        rtol=1e-10,
                        msg=f"{mk}/loss: compiled vs eager mismatch",
                    )
            finally:
                os.chdir(old_cwd)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestCheckpointRetention(unittest.TestCase):
    """Test where periodic checkpoints land and how many are kept."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def _run_and_collect_steps(
        self,
        config: dict,
        before_run: Callable[[str], None] | None = None,
    ) -> tuple[list[int], str]:
        """Train in a scratch directory and report the surviving checkpoints.

        ``before_run`` receives the checkpoint directory and may seed it, which
        is how a rerun over an earlier run's output is set up.
        """
        tmpdir = tempfile.mkdtemp(prefix="pt_expt_save_dir_")
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            if before_run is not None:
                before_run(os.path.join(tmpdir, "ckpts"))
            get_trainer(config).run()

            ckpt_dir = os.path.join(tmpdir, "ckpts")
            saved = sorted(
                int(name[len("model.ckpt-") : -len(".pt")])
                for name in os.listdir(ckpt_dir)
                if name.startswith("model.ckpt-")
            )
            return saved, os.path.realpath(os.path.join(tmpdir, "model.ckpt.pt"))
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_save_dir_holds_a_sliding_window_of_checkpoints(self) -> None:
        config = _make_config(self.data_dir, numb_steps=6)
        config["training"]["save_freq"] = 2
        config["training"]["save_dir"] = "ckpts"
        config["training"]["max_ckpt_keep"] = 2
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        saved, latest = self._run_and_collect_steps(config)

        self.assertEqual(saved, [4, 6])
        self.assertTrue(latest.endswith(os.path.join("ckpts", "model.ckpt-6.pt")))

    def test_rerun_in_a_finished_directory_keeps_its_own_checkpoints(self) -> None:
        """A short rerun is not pruned in favour of a longer run's leftovers."""
        config = _make_config(self.data_dir, numb_steps=2)
        config["training"]["save_freq"] = 1
        config["training"]["save_dir"] = "ckpts"
        config["training"]["max_ckpt_keep"] = 2
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        def leave_stale_checkpoints(ckpt_dir: str) -> None:
            os.makedirs(ckpt_dir, exist_ok=True)
            for step in (900, 1000):
                open(os.path.join(ckpt_dir, f"model.ckpt-{step}.pt"), "w").close()

        saved, latest = self._run_and_collect_steps(
            config, before_run=leave_stale_checkpoints
        )

        self.assertEqual(saved, [1, 2])
        self.assertTrue(latest.endswith(os.path.join("ckpts", "model.ckpt-2.pt")))

    def test_diverged_interval_is_not_checkpointed(self) -> None:
        """A non-finite gradient aborts the run before anything is written.

        Display is switched off so the run reaches the checkpoint boundary:
        the loss report would otherwise reject the NaN first, which leaves the
        gradient guard untested.
        """
        config = _make_config(self.data_dir, numb_steps=2)
        config["training"]["gradient_max_norm"] = 1.0
        config["training"]["save_freq"] = 1
        config["training"]["disp_training"] = False
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        tmpdir = tempfile.mkdtemp(prefix="pt_expt_diverged_")
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            trainer = get_trainer(config)
            # An infinite weight drives the forward, and therefore the whole
            # gradient, out of the finite range on the very first step.
            with torch.no_grad():
                next(iter(trainer.model.parameters())).fill_(float("inf"))

            with self.assertRaisesRegex(RuntimeError, "diverged"):
                trainer.run()

            self.assertEqual(
                [name for name in os.listdir(tmpdir) if name.endswith(".pt")],
                [],
            )
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_keep_ratio_retains_the_tail_of_the_run(self) -> None:
        config = _make_config(self.data_dir, numb_steps=6)
        config["training"]["save_freq"] = 2
        config["training"]["save_dir"] = "ckpts"
        config["training"]["ckpt_keep_ratio"] = 0.5
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        saved, _ = self._run_and_collect_steps(config)

        # 3 periodic checkpoints; ceil(0.5 * 3) = 2 most recent are kept.
        self.assertEqual(saved, [4, 6])


class TestEmaCheckpoints(unittest.TestCase):
    """Test the EMA-smoothed weights and the checkpoints carrying them."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = data_dir

    def _make_ema_config(self, numb_steps: int = 4) -> dict:
        config = _make_config(self.data_dir, numb_steps=numb_steps)
        config["training"]["enable_ema"] = True
        config["training"]["ema_decay"] = 0.9
        config["training"]["save_freq"] = numb_steps
        config = update_deepmd_input(config, warning=False)
        return normalize(config)

    def test_ema_checkpoint_holds_smoothed_weights(self) -> None:
        tmpdir = tempfile.mkdtemp(prefix="pt_expt_ema_")
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            trainer = get_trainer(self._make_ema_config())
            trainer.run()

            ema_ckpt = os.path.join(tmpdir, "model_ema.ckpt-4.pt")
            self.assertTrue(os.path.exists(ema_ckpt))
            ema_alias = os.path.join(tmpdir, "model_ema.ckpt.pt")
            self.assertTrue(os.path.exists(ema_alias))
            if platform.system() != "Windows":
                self.assertTrue(os.path.islink(ema_alias))

            ema_state = torch.load(ema_ckpt, weights_only=True)
            live_state = torch.load(
                os.path.join(tmpdir, "model.ckpt-4.pt"), weights_only=True
            )
            # A deployment snapshot carries neither optimizer nor EMA state.
            self.assertNotIn("optimizer", ema_state)
            self.assertNotIn("ema", ema_state)
            self.assertIn("ema", live_state)

            # The smoothed weights lag the live ones after a few updates.
            differing = [
                key
                for key, value in ema_state["model"].items()
                if isinstance(value, torch.Tensor)
                and torch.is_floating_point(value)
                and not torch.equal(value, live_state["model"][key])
            ]
            self.assertTrue(differing, "EMA weights should differ from live weights")
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_restart_restores_the_ema_shadow(self) -> None:
        tmpdir = tempfile.mkdtemp(prefix="pt_expt_ema_restart_")
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            trainer = get_trainer(self._make_ema_config())
            trainer.run()
            shadow = {
                key: value.clone()
                for key, value in trainer.model_ema.shadow_params.items()
            }

            resumed = get_trainer(
                self._make_ema_config(numb_steps=8),
                restart_model=os.path.join(tmpdir, "model.ckpt-4.pt"),
            )
            self.assertEqual(resumed.start_step, 4)
            for key, value in shadow.items():
                torch.testing.assert_close(resumed.model_ema.shadow_params[key], value)
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
