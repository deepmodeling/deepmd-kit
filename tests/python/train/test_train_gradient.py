# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training derivatives, missing labels and finite gradient updates."""

import unittest
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.config.input import (
    normalize,
)
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.batch import (
    next_training_batch,
)
from deepmd.data.progress import (
    preserve_training_data_progress,
)
from deepmd.data.samples import (
    make_stat_input,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.execution.graph import (
    forward_graph,
)
from deepmd.execution.kernels.dispatch import (
    triton_available,
)
from deepmd.train.batches import (
    to_device,
)
from deepmd.train.loss.ener import (
    EnergyLoss,
)
from deepmd.train.update.gradient import (
    NonFiniteGradGuard,
    clip_grad_norm_,
    compute_grad_norm_,
)
from deepmd.train.workflow import (
    get_trainer,
)

from ...cases.training.restart import (
    _config,
    _write_lmdb,
)
from ..execution.programs.compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)


class TestClipGradNorm(unittest.TestCase):
    def test_leaves_small_gradients_unchanged(self) -> None:
        p = torch.nn.Parameter(torch.zeros(1, device="cpu"))
        p.grad = torch.tensor([0.5], device="cpu")
        norm = clip_grad_norm_([p], max_norm=1.0)

        self.assertTrue(torch.isfinite(norm))
        self.assertAlmostEqual(p.grad.item(), 0.5, places=5)

    def test_empty_parameters(self) -> None:
        norm = clip_grad_norm_([], max_norm=1.0)

        self.assertEqual(norm.item(), 0.0)

    def test_ignores_empty_gradient_tensors(self) -> None:
        empty = torch.nn.Parameter(torch.empty(0, device="cpu"))
        empty.grad = torch.empty(0, device="cpu")
        scalar = torch.nn.Parameter(torch.zeros(1, device="cpu"))
        for stable in (True, False):
            with self.subTest(stable=stable):
                empty_norm = clip_grad_norm_([empty], max_norm=1.0, stable=stable)
                self.assertEqual(empty_norm.item(), 0.0)
                scalar.grad = torch.tensor([2.0], device="cpu")
                norm = clip_grad_norm_([empty, scalar], max_norm=1.0, stable=stable)
                self.assertAlmostEqual(norm.item(), 2.0, places=5)
                self.assertAlmostEqual(scalar.grad.item(), 1.0, places=5)

    def test_stable_norm_survives_float32_overflow(self) -> None:
        # A single parameter whose gradient sum-of-squares overflows float32 is
        # still clipped via the scaled reduction rather than aborting.
        p = torch.nn.Parameter(torch.zeros(128, dtype=torch.float32, device="cpu"))
        p.grad = torch.full(
            (128,), 1.0e19, dtype=torch.float32, device="cpu", requires_grad=True
        )

        norm, coef = compute_grad_norm_([p], max_norm=2.0)
        self.assertFalse(norm.requires_grad or coef.requires_grad)
        total_norm = clip_grad_norm_([p], max_norm=2.0)  # stable=True (default)
        self.assertFalse(total_norm.requires_grad)
        clipped_norm = torch.linalg.vector_norm(p.grad.double())

        self.assertEqual(total_norm.dtype, torch.float64)
        self.assertTrue(torch.isfinite(total_norm))
        self.assertAlmostEqual(clipped_norm.item(), 2.0, places=5)

    @unittest.skipUnless(
        triton_available(torch.device("cuda")), "CUDA Triton gradient reduction"
    )
    def test_cuda_gradient_range(self) -> None:
        params = []
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for length in (4099, 73):
                p = torch.nn.Parameter(torch.empty(length, device="cuda", dtype=dtype))
                p.grad = torch.randn_like(p)
                params.append(p)
        for magnitude in (1e-35, 1e35):
            for p in params[-2:]:
                p.grad.fill_(magnitude)
            for active in (params[-2:], params):
                grads = [p.grad.double() for p in active]
                expected = torch.linalg.vector_norm(torch.cat(grads))
                norm, coef = compute_grad_norm_(active, 2.0)
                torch.testing.assert_close(norm, expected, rtol=1e-12, atol=0)
                torch.testing.assert_close(
                    coef, (2.0 / (expected + 1e-6)).clamp_max(1), rtol=1e-12, atol=0
                )
                for p, grad in zip(active, grads, strict=True):
                    torch.testing.assert_close(p.grad.double(), grad, rtol=0, atol=0)
                torch.testing.assert_close(
                    compute_grad_norm_(active, 2.0)[0], norm, rtol=0, atol=0
                )
        for value in (float("inf"), float("nan")):
            params[1].grad[0] = value
            norm, _ = compute_grad_norm_(params, 2.0)
            torch.testing.assert_close(norm, norm.new_tensor(value), equal_nan=True)

        double = torch.nn.Parameter(torch.empty(2, dtype=torch.float64, device="cuda"))
        double.grad = double.new_tensor([3e200, 4e200])
        norm, _ = compute_grad_norm_([double], 2.0)
        torch.testing.assert_close(norm, double.new_tensor(5e200))

    def test_nonfinite_grad_is_deferred_to_guard(self) -> None:
        for stable in (True, False):
            for grad_value in (float("nan"), float("inf")):
                with self.subTest(stable=stable, grad_value=grad_value):
                    p = torch.nn.Parameter(torch.zeros(4, device="cpu"))
                    p.grad = torch.full((4,), grad_value, device="cpu")

                    total_norm = clip_grad_norm_([p], max_norm=1.0, stable=stable)

                    self.assertFalse(torch.isfinite(total_norm))
                    guard = NonFiniteGradGuard()
                    guard.update(total_norm)
                    with self.assertRaisesRegex(RuntimeError, "p"):
                        guard.raise_if_nonfinite(lambda: [("p", p)])


class TestNonFiniteGradGuard(unittest.TestCase):
    @staticmethod
    def _named(grad_value: float):
        p = torch.nn.Parameter(torch.zeros(2, device="cpu"))
        p.grad = torch.full((2,), grad_value, device="cpu")
        return lambda: [("layer.weight", p)]

    def test_empty_and_finite_intervals(self) -> None:
        guard = NonFiniteGradGuard()
        guard.raise_if_nonfinite(self._named(1.0))
        guard.update(torch.tensor(1.0, device="cpu"))
        guard.update(torch.tensor(3.0, device="cpu"))
        guard.raise_if_nonfinite(self._named(1.0))

    def test_remote_failure_is_agreed_before_diagnostics(self) -> None:
        # Even a rank with no local update must join the agreement. In FSDP,
        # accessing the gradients for diagnostics may itself be collective.
        guard = NonFiniteGradGuard()
        events = []

        def agree(gathered, local_flag):
            self.assertFalse(local_flag)
            events.append("agree")
            gathered[:] = [False, True]

        def named_parameters():
            events.append("diagnostics")
            return self._named(1.0)()

        with (
            patch("deepmd.train.update.gradient.dist.get_world_size", return_value=2),
            patch(
                "deepmd.train.update.gradient.dist.all_gather_object",
                side_effect=agree,
            ),
            self.assertRaisesRegex(RuntimeError, "Non-finite gradient norm"),
        ):
            guard.raise_if_nonfinite(named_parameters, synchronize=True)
        self.assertEqual(events, ["agree", "diagnostics"])

    def test_reports_offending_parameter(self) -> None:
        guard = NonFiniteGradGuard()
        guard.update(torch.tensor(float("nan"), device="cpu"))
        with self.assertRaisesRegex(RuntimeError, "layer.weight"):
            guard.raise_if_nonfinite(self._named(float("nan")))

    def test_reports_reduction_overflow(self) -> None:
        # The norm was flagged non-finite, yet every individual gradient is
        # currently finite, so the message reports the deferred diagnostic state.
        guard = NonFiniteGradGuard()
        guard.update(torch.tensor(float("inf"), device="cpu"))
        with self.assertRaisesRegex(RuntimeError, "checkpoint interval"):
            guard.raise_if_nonfinite(self._named(1.0))

        # A later finite interval starts with a clear flag.
        guard.update(torch.tensor(1.0, device="cpu"))
        guard.raise_if_nonfinite(self._named(1.0))


@pytest.mark.parametrize("force_set", [0, 1])
def test_mixed_set_statistics_and_force_gradient(
    tmp_path: Path, force_set: int
) -> None:
    """Each label contributes exactly once regardless of which set is read first."""
    (tmp_path / "type.raw").write_text("0\n")
    (tmp_path / "nopbc").touch()
    for index in range(2):
        folder = tmp_path / f"set.{index:03d}"
        folder.mkdir()
        if index == force_set:
            np.save(folder / "coord.npy", [[1.0, 0.0, 0.0]])
            np.save(folder / "force.npy", [[3.0, 3.0, 3.0]])
        else:
            np.save(folder / "coord.npy", [[4.0, 0.0, 0.0]])
            np.save(folder / "energy.npy", [[7.0]])

    loss = EnergyLoss(starter_learning_rate=1.0, start_pref_e=1.0, start_pref_f=1.0)
    data = DeepmdDataSystem([str(tmp_path)], "mixed:2", 1)
    data.add_data_requirements(loss.label_requirement)
    with preserve_training_data_progress({"statistics": data}):
        samples = make_stat_input(data, nbatches=2)
        bias, _ = compute_output_stats(samples, 1, "energy")
    np.testing.assert_allclose(bias["energy"], [[7.0]])

    inputs, labels = to_device(next_training_batch(data))
    coord = inputs["coord"]
    weight = coord.new_tensor(1.0, requires_grad=True)
    model = {
        "energy": torch.full_like(labels["energy"], 7.0),
        "force": (coord[:, :1] * weight).expand(-1, 3),
        "mask": inputs["atype"] >= 0,
    }
    value, metrics = loss(1.0, 1, model, labels)
    value.backward()
    # Only x = 1 carries force labels. The objective is (w - 3)^2.
    assert value.item() == 4.0
    assert metrics["rmse_f"].item() == 2.0
    assert weight.grad.item() == -4.0


def _mixed_hessian_config(path: Path, *, mode: str) -> dict:
    """Supervise only second derivatives on a batch of three- and four-atom frames."""
    _write_lmdb(path, mixed=True)
    config = _config(path, mode=mode, multitask=False)
    config["training"]["numb_steps"] = 1
    config["training"]["training_data"]["batch_size"] = "mix:24"
    config["loss"].update(
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
    )
    return config


@pytest.mark.parametrize("method", ["exact", "finite_difference"])
def test_molecular_hvp_dropout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """A uniform translation has zero curvature for every fixed dropout mask."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / "data.lmdb"
    _write_lmdb(path, mixed=True, periodic=False)
    config = _config(path, mode="ragged", multitask=False)
    config["loss"].update(start_pref_h=1.0, limit_pref_h=1.0, hvp={"method": method})
    molecule = {
        "type": "unimol",
        "encoder_layers": 1,
        "encoder_embed_dim": 8,
        "encoder_ffn_embed_dim": 8,
        "encoder_attention_heads": 2,
        "single_precision_basis": False,
        "seed": 17,
    }
    model = config["model"]
    local = model["descriptor"]
    model["descriptor"] = molecule
    if method == "finite_difference":
        config["loss"]["hvp"]["displacement"] = 1e-3
        with pytest.raises(ValueError, match="attention_dropout, dropout, emb_dropout"):
            get_trainer(normalize(config))
        molecule.update(
            dropout=0.0, emb_dropout=0.0, attention_dropout=0.0, activation_dropout=0.1
        )
        model["descriptor"] = {"type": "hybrid", "list": [local, molecule]}
        with pytest.raises(ValueError, match="activation_dropout"):
            get_trainer(normalize(config))
        molecule["activation_dropout"] = 0.0

    trainer = get_trainer(normalize(config))
    try:
        batch = trainer.get_data()
        batch.labels["hvp_probe"].fill_(1.0)
        batch.labels["hvp"].zero_()
        _, metrics, _ = trainer.wrapper(**batch.inputs, label=batch.labels, cur_lr=1e-3)
        assert metrics["rmse_hvp"] < 1e-8
    finally:
        trainer._close_data_systems()


def test_bounded_hvp_reselects_displaced_neighbors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each force evaluation must select its own nearest neighbor."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    config = _mixed_hessian_config(tmp_path / "data.lmdb", mode="lmdb")
    config["model"]["descriptor"]["sel"] = [0, 1]
    h = 0.01
    config["loss"]["hvp"] = {"method": "finite_difference", "displacement": h}
    trainer = get_trainer(config)
    try:
        model = trainer.tasks["Default"].model
        batch = trainer.get_data()
        coord, atype = batch.inputs["coord"], batch.inputs["atype"]
        assert (atype < 0).any()
        # The central O switches between the H atoms at -1 and +1 angstrom.
        coord.zero_()
        coord[..., 0] = coord.new_tensor([0.001, -1.0, 1.0, 3.5])
        probe = batch.labels["hvp_probe"][..., 0]
        probe[:] = (atype >= 0)[..., None]
        probe[:, 0, 0] = -1
        batch.labels["hvp"].zero_()
        minus = model(coord - h * probe, atype, box=batch.inputs["box"])["force"]
        plus = model(coord + h * probe, atype, box=batch.inputs["box"])["force"]
        assert (minus[:, 0, 0] * plus[:, 0, 0] < 0).all()
        dof = 3 * (atype >= 0).sum(dim=1)
        product = (minus - plus) / (2 * h)
        expected = (product.square().sum(dim=(1, 2)) / dof.square()).mean()
        actual, _, _ = trainer.wrapper(
            **batch.inputs,
            label=batch.labels,
            cur_lr=1e-3,
            prepared_batch=batch.geometry(model),
        )
        torch.testing.assert_close(actual, expected)
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        torch.testing.assert_close(
            torch.autograd.grad(actual, parameters, allow_unused=True),
            torch.autograd.grad(expected, parameters, allow_unused=True),
        )
    finally:
        trainer._close_data_systems()


@REQUIRES_SUPPORTED_COMPILE
@pytest.mark.parametrize("mode", ["ragged", "lmdb"])
def test_compiled_mixed_hessian_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Compilation preserves Hessians, their projections and parameter gradients."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    config = _mixed_hessian_config(tmp_path / "data.lmdb", mode=mode)
    if mode == "lmdb":
        # Each species network receives one vacancy and a dynamic number
        # of occupied rows, including zero when no edge of that type wins.
        config["model"]["descriptor"].update(
            sel=[1, 1], neuron=[2], type_one_side=False
        )
    config["training"]["enable_compile"] = True
    trainer = get_trainer(config)
    try:
        inputs, labels = trainer.get_data()
        assert (inputs["atype"] < 0).any()
        task = trainer.tasks["Default"]
        model = task.model
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        with trainer._training_context("Default"):
            expected = forward_graph(model, **inputs, compute_hessian=True)["hessian"]
            loss, metrics, _ = trainer.wrapper(**inputs, cur_lr=1e-3, label=labels)
            executor = task.executor
            assert executor._graphs
            result = executor(
                **inputs,
                compute_hessian=True,
                request=task.loss.required_outputs,
            )
            probes = (
                torch.randint(
                    2,
                    (*inputs["atype"].shape, 3, 2),
                    generator=torch.Generator().manual_seed(19),
                ).to(expected)
                * 2
                - 1
            )
            products = forward_graph(
                model,
                **inputs,
                probes=probes,
                request=frozenset({"hvp"}),
                executor=executor,
            )["hvp"]
            assert any(key.num_probes == probes.shape[-1] for key in executor._graphs)
        torch.testing.assert_close(result["hessian"], expected)
        projected = (expected @ probes.flatten(1, 2)).reshape_as(probes)
        torch.testing.assert_close(products, projected)
        residual = expected - labels["hessian"].reshape_as(expected)
        dof = 3 * (inputs["atype"] >= 0).sum(dim=1)
        ref_loss = (residual.square().sum(dim=(1, 2)) / dof.square()).mean()
        torch.testing.assert_close(loss, ref_loss)
        torch.testing.assert_close(metrics["rmse_h"], ref_loss.sqrt())
        for value, target, retain in (
            (loss, ref_loss, True),
            (products.square().sum(), projected.square().sum(), False),
        ):
            actual = torch.autograd.grad(value, parameters, allow_unused=True)
            reference = torch.autograd.grad(
                target, parameters, allow_unused=True, retain_graph=retain
            )
            assert any(grad is not None and grad.any() for grad in reference)
            for p, grad, ref in zip(parameters, actual, reference, strict=True):
                torch.testing.assert_close(
                    grad if grad is not None else torch.zeros_like(p),
                    ref if ref is not None else torch.zeros_like(p),
                )
    finally:
        trainer._close_data_systems()
