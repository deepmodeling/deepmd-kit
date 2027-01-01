# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training with curvature labels, dynamic neighbors and displacement probes."""

from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.topology.geometry import (
    build_topologies,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)
from deepmd.train.session.input import (
    normalize,
)
from deepmd.train.session.loop import (
    Trainer,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.training.restart import (
    _config,
    _write_lmdb,
)


@pytest.mark.parametrize(
    "preset",
    [
        "dpa4.5-nano-v20261111",
        "dpa4c-mini-v20261111",
    ],
)
def test_projected_hessian_training(preset: str) -> None:
    """Joint supervision preserves the center and the projected Hessian gradients."""
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.config.task_names import (
        DEFAULT_TASK_KEY,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )
    from deepmd.execution.search.method import (
        build_neighbor_graph_for_method,
    )
    from deepmd.train.loss.potential.energy import (
        EnergyLoss,
    )
    from deepmd.train.session.objective import (
        TrainingObjective,
        predict,
    )
    from deepmd.train.session.tasks import (
        TrainingTask,
    )

    dtype = torch.float64
    params = expand_model_preset(
        {
            "preset": preset,
            "type_map": ["O", "H"],
            "preset_out_bias": {"energy": [-4.25, 0.0]},
            "descriptor": {"precision": "float64", "seed": 42},
            "fitting_net": {"precision": "float64", "seed": 43},
        }
    )
    if params["descriptor"]["type"] == "dpa4":
        params["descriptor"]["sel"] = [32, 32]
    model = build(params).cpu().eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.82, 0.06, -0.11], [0.2, 1.0, 0.35]]], dtype=dtype
    )
    atype = torch.tensor([[0, 1, 1]])
    probes = (
        torch.randint(
            2, (1, 3, 3, 2), generator=torch.Generator().manual_seed(GLOBAL_SEED)
        ).to(dtype)
        * 2
        - 1
    )

    def energy(positions: torch.Tensor) -> torch.Tensor:
        # A coordinate-space reference differentiates the entire energy,
        # including topology construction, independently of force assembly.
        atomic = model.atomic_model
        graph = build_neighbor_graph_for_method(
            "dense", positions, atype, None, model.get_rcut(), atomic.pair_excl
        )
        topologies = build_topologies(
            atomic.required_topologies(),
            positions.reshape(-1, 3),
            graph.n_node,
            None,
            atype=atype.reshape(-1),
            pair_excl=atomic.pair_excl,
        )
        return atomic.forward_common_atomic_graph(
            graph, atype.reshape(-1), topologies=topologies
        )["energy"].sum()

    hessian = torch.autograd.functional.hessian(
        energy, coord, create_graph=True
    ).reshape(1, 9, 9)
    target = (hessian @ probes.reshape(1, 9, 2)).reshape_as(probes)
    weights = tuple(p for p in model.parameters() if p.requires_grad)

    def gradients(value: torch.Tensor, *, retain: bool = False) -> torch.Tensor:
        grads = torch.autograd.grad(
            value, weights, allow_unused=True, retain_graph=retain
        )
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).flatten()
                for p, g in zip(weights, grads, strict=True)
            ]
        )

    dimension = coord.numel()
    full_loss = hessian.square().sum() / dimension**2
    projected_loss = target.square().sum() / (dimension**2 * probes.shape[-1])
    full_gradient = gradients(full_loss, retain=True)
    projected_gradient = gradients(projected_loss)
    assert full_gradient.norm() > 0 and projected_gradient.norm() > 0
    labels = {
        "energy": torch.zeros(1, 1, dtype=dtype),
        "force": torch.zeros_like(coord),
        "virial": torch.zeros(1, 9, dtype=dtype),
        "find_energy": 1.0,
        "find_force": 1.0,
        "find_virial": 1.0,
    }

    def supervised(curvature: float, options: dict | None) -> TrainingObjective:
        objective = EnergyLoss(
            starter_learning_rate=1.0,
            start_pref_e=1.0,
            limit_pref_e=1.0,
            start_pref_f=1.0,
            limit_pref_f=1.0,
            start_pref_v=1.0,
            limit_pref_v=1.0,
            start_pref_h=curvature,
            limit_pref_h=curvature,
            hvp=options,
        )
        task = TrainingTask(DEFAULT_TASK_KEY, model, objective)
        return TrainingObjective({task.key: task}).train()

    baseline = supervised(0.0, None)
    center = forward_graph(model, coord, atype)
    for options, expected, expected_gradient, tol in (
        (None, hessian, full_gradient, 1e-10),
        ({"num_probes": 2}, target, projected_gradient, 1e-10),
        (
            {"num_probes": 2, "method": "finite_difference", "displacement": 1e-5},
            target,
            projected_gradient,
            1e-6,
        ),
    ):
        if options is None:
            key, metric = "hessian", "rmse_h"
            data = {"hessian": torch.zeros_like(hessian), "find_hessian": 1.0}
        else:
            key, metric = "hvp", "rmse_hvp"
            data = {"hvp_probe": probes, "hvp": torch.zeros_like(probes)}
        wrapper = supervised(1.0, options)
        batch_labels = labels | data
        geometries = []
        loss, metrics, _, _ = wrapper(
            coord, atype, label=batch_labels, cur_lr=1.0, geometries=geometries
        )
        assert len(geometries) == (5 if options and "displacement" in options else 1)
        center_loss, _, _, _ = baseline(coord, atype, label=labels, cur_lr=1.0)
        extra = loss - center_loss
        actual_gradient = gradients(extra)
        assert (
            actual_gradient - expected_gradient
        ).norm() <= tol * expected_gradient.norm()
        assert loss.isfinite() and metrics[metric] > 0
        assert {"rmse_e", "rmse_f", "rmse_v"} <= metrics.keys()
        nprobes = 1 if options is None else probes.shape[-1]
        torch.testing.assert_close(
            extra,
            expected.square().sum() / (dimension**2 * nprobes),
            atol=0.0,
            rtol=tol,
        )
        torch.testing.assert_close(
            metrics[metric],
            expected.norm() / (coord.numel() * nprobes**0.5),
            atol=0.0,
            rtol=tol,
        )
        output = predict(
            wrapper.tasks[DEFAULT_TASK_KEY].training_evaluator,
            AtomicFrames(coord, atype),
            probe=batch_labels.get("hvp_probe"),
        )
        for field in ("energy", "force", "virial"):
            torch.testing.assert_close(
                output[field],
                center[field].reshape_as(output[field]),
                rtol=1e-10,
                atol=1e-12,
            )
        assert output[key].shape == expected.shape
        assert (output[key] - expected).norm() <= tol * expected.norm()


def _mixed_hessian_config(path: Path, *, mode: str) -> dict:
    """Supervise only second derivatives on a batch of three- and four-atom frames."""
    _write_lmdb(path, mixed=True)
    model = se_a_water_model() if mode == "lmdb" else SMALL_DPA1_CONFIG
    config = _config(path, mode=mode, multitask=False, model=model)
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
    config = _config(path, mode="ragged", multitask=False, model=SMALL_DPA1_CONFIG)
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
            Trainer(normalize(config))
        molecule.update(
            dropout=0.0, emb_dropout=0.0, attention_dropout=0.0, activation_dropout=0.1
        )
        model["descriptor"] = {"type": "hybrid", "list": [local, molecule]}
        with pytest.raises(ValueError, match="activation_dropout"):
            Trainer(normalize(config))
        molecule["activation_dropout"] = 0.0

    trainer = Trainer(normalize(config))
    try:
        batch = trainer.next_batch()
        batch.labels["hvp_probe"].fill_(1.0)
        batch.labels["hvp"].zero_()
        _, metrics, _, _ = trainer.wrapper(
            **batch.inputs, label=batch.labels, cur_lr=1e-3
        )
        assert metrics["rmse_hvp"] < 1e-8
    finally:
        trainer.close()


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
    trainer = Trainer(config)
    try:
        model = trainer.tasks["Default"].model
        batch = trainer.next_batch()
        coord, atype = batch.inputs["coord"], batch.inputs["atype"]
        assert (atype < 0).any()
        # The central O switches between the H atoms at -1 and +1 angstrom.
        coord.zero_()
        coord[..., 0] = coord.new_tensor([0.001, -1.0, 1.0, 3.5])
        probe = batch.labels["hvp_probe"][..., 0]
        probe[:] = (atype >= 0)[..., None]
        probe[:, 0, 0] = -1
        batch.labels["hvp"].zero_()
        # Construct the physical displacement independently of the label dtype.
        delta = coord.new_full(coord.shape, h)
        delta[atype < 0] = 0
        delta[:, 0, 0] = -h
        minus = forward_graph(model, coord - delta, atype, box=batch.inputs["box"])[
            "force"
        ]
        plus = forward_graph(model, coord + delta, atype, box=batch.inputs["box"])[
            "force"
        ]
        assert (minus[:, 0, 0] * plus[:, 0, 0] < 0).all()
        dof = 3 * (atype >= 0).sum(dim=1)
        product = (minus - plus) / (2 * h)
        expected = (product.square().sum(dim=(1, 2)) / dof.square()).mean()
        actual, _, _, _ = trainer.wrapper(
            **batch.inputs,
            label=batch.labels,
            cur_lr=1e-3,
            prepared_batch=batch.geometry(trainer.tasks["Default"].training_evaluator),
        )
        torch.testing.assert_close(actual, expected)
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        torch.testing.assert_close(
            torch.autograd.grad(actual, parameters, allow_unused=True),
            torch.autograd.grad(expected, parameters, allow_unused=True),
        )
    finally:
        trainer.close()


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
            sel=[1, 1], neuron=[2], axis_neuron=2, type_one_side=False
        )
    config["training"]["enable_compile"] = True
    trainer = Trainer(config)
    try:
        inputs, labels = trainer.next_batch()
        assert (inputs["atype"] < 0).any()
        task = trainer.tasks["Default"]
        model = task.model
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        with trainer._training_context("Default"):
            expected = forward_graph(model, **inputs, compute_hessian=True)["hessian"]
            loss, metrics, _, _ = trainer.wrapper(**inputs, cur_lr=1e-3, label=labels)
            executor = task.executor
            assert executor._graphs
            result = forward_graph(
                model,
                **inputs,
                executor=executor,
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
            torch.testing.assert_close(actual, reference)
    finally:
        trainer.close()


@pytest.mark.parametrize("use_default", [False, True])
def test_curvature_follows_coordinate_precision(use_default: bool) -> None:
    """Mixed-precision directions must not change the precision of a prediction."""
    from deepmd import (
        execution,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.train.session.objective import (
        predict,
    )

    model = build(se_a_water_model()).cpu().eval()
    direction_dtype = interface_dtype(torch)
    dtype = torch.float32 if direction_dtype == torch.float64 else torch.float64
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.82, 0.06, -0.11], [0.2, 1.0, 0.35]]], dtype=dtype
    )
    atype = torch.tensor([[0, 1, 1]], dtype=torch.int64)
    direction = torch.tensor([1.0, -1.0, 1.0], dtype=direction_dtype)
    probes = torch.zeros_like(coord, dtype=direction_dtype)
    probes[0, 0] = direction
    probes = probes.unsqueeze(-1)

    target = execution.Target(
        coord.device, geometry_dtype=None if use_default else dtype
    )
    geometry_dtype = interface_dtype(torch) if use_default else dtype
    positions = coord.to(geometry_dtype)
    result = forward_graph(model, positions, atype, compute_hessian=True)
    exact = forward_graph(model, positions, atype, probes=probes)
    evaluator = execution.bind(
        model,
        execution.Request(("hvp",), hvp_method="finite_difference", step=1e-3),
        target,
        graph_method="dense",
    )
    finite = predict(evaluator, AtomicFrames(coord, atype), probe=probes)
    assert result["hessian"].dtype == result["force"].dtype == geometry_dtype
    expected = (result["hessian"] @ probes.to(geometry_dtype).flatten(1, 2)).reshape_as(
        probes
    )
    assert torch.count_nonzero(expected)
    torch.testing.assert_close(exact["hvp"], expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(finite["hvp"], expected, rtol=1e-2, atol=1e-2)


def test_joint_curvature_restores_both_cartesian_axes() -> None:
    """A hole between real atoms disappears from each physical Hessian axis."""
    from deepmd import (
        execution,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.train.session.objective import (
        predict,
    )

    model = build(se_a_water_model()).cpu().eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.82, 0.06, -0.11], [0.2, 1.0, 0.35]]], dtype=torch.float64
    ).expand(2, -1, -1)
    types = torch.tensor([[0, 1, 1], [0, -1, 1]])
    frames = AtomicFrames(coord, types)
    directions = torch.arange(30, dtype=coord.dtype).reshape(5, 3, 2) / 30
    request = execution.Request(("hessian", "hvp"), parameter_gradients=("hvp",))
    target = execution.Target(coord.device)
    evaluate = execution.bind(model, request, target, graph_method="dense")
    joint = evaluate(frames, hvp_probe=directions)
    reference = execution.bind(model, request, target)(frames, hvp_probe=directions)
    torch.testing.assert_close(dict(joint), dict(reference))
    weights = tuple(p for p in model.parameters() if p.requires_grad)
    torch.testing.assert_close(
        torch.autograd.grad(joint["hvp"].square().sum(), weights, allow_unused=True),
        torch.autograd.grad(
            reference["hvp"].square().sum(), weights, allow_unused=True
        ),
    )

    probes = coord.new_zeros((*coord.shape, 2))
    probes[types >= 0] = directions
    padded = predict(evaluate, frames, probe=probes)
    assert padded["hessian"].shape == (2, 9, 9)
    assert not padded["hessian"][1, 3:6].any()
    assert not padded["hessian"][1, :, 3:6].any()
    product = padded["hessian"] @ probes.flatten(1, 2)
    torch.testing.assert_close(product.reshape_as(probes), padded["hvp"])
