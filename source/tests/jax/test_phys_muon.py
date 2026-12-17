# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit, PyTorch-parity, and integration tests for pure JAX PhysMuon."""

from __future__ import (
    annotations,
)

import json
import math
from copy import (
    deepcopy,
)
from importlib.util import (
    find_spec,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import numpy as np
import optax
import pytest
from packaging.version import (
    Version,
)

from deepmd.jax.env import (
    OptState,
    jax,
    jnp,
    nnx,
)
from deepmd.jax.optimizer import (
    build_optimizer,
    build_phys_muon,
    update_optimizer,
)
from deepmd.jax.optimizer.phys_muon import (
    compute_muon_grad_fluctuations,
)
from deepmd.utils.argcheck import (
    normalize,
)

TEST_PT = find_spec("torch") is not None


def _make_sample_params(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "rect_wide": rng.standard_normal((6, 10)).astype(np.float32),
        "square": rng.standard_normal((8, 8)).astype(np.float32),
        "sliced": rng.standard_normal((3, 6, 8)).astype(np.float32),
        "bias": rng.standard_normal((8,)).astype(np.float32),
        "adam_scale": rng.standard_normal((6, 6)).astype(np.float32),
        "adamw_proj": rng.standard_normal((6, 6)).astype(np.float32),
        "radial.embedding.w": rng.standard_normal((6, 6)).astype(np.float32),
    }


@pytest.mark.skipif(not TEST_PT, reason="requires PyTorch for parity check")
@pytest.mark.parametrize("shadow", [True, False])
@pytest.mark.parametrize("gate", [True, False])
@pytest.mark.parametrize("enable_gram", [True, False])
@pytest.mark.parametrize("magma_muon", [True, False])
def test_torch_trajectory_parity(
    shadow: bool, gate: bool, enable_gram: bool, magma_muon: bool
) -> None:
    """JAX PhysMuon matches PyTorch PhysMuonOptimizer across modes and switch step."""
    import torch

    from deepmd.pt.optimizer.phys_muon import (
        PhysMuonOptimizer,
    )

    init_np = _make_sample_params(seed=17)
    jax_params = {k: jnp.asarray(v) for k, v in init_np.items()}
    pt_named = [
        (k, torch.nn.Parameter(torch.from_numpy(v.copy()))) for k, v in init_np.items()
    ]
    common = {
        "momentum": 0.95,
        "weight_decay": 0.03,
        "adam_betas": (0.9, 0.95),
        "lr_adjust": 0.0,
        "lr_adjust_coeff": 0.18,
        "muon_mode": "slice",
        "enable_gram": enable_gram,
        "magma_muon": magma_muon,
        "adam_patterns": ("radial.embedding",),
        "start_step": 3,
        "beta_fast": 0.90,
        "beta_slow": 0.995,
        "w_fast": 0.0 if not gate else 0.3,
        "gate": gate,
        "w_max": 0.3,
        "gate_beta": 0.9,
        "shadow": shadow,
    }
    tx = build_phys_muon(**common)
    state = tx.init(jax_params)
    pt_opt = PhysMuonOptimizer(
        [p for _, p in pt_named],
        lr=1e-2,
        named_parameters=pt_named,
        flash_muon=False,
        use_foreach=False,
        **common,
    )

    rng = np.random.default_rng(101)
    for step in range(8):
        grads_np = {
            k: rng.standard_normal(v.shape).astype(np.float32)
            * (-1.0 if step % 3 == 1 else 1.0)
            for k, v in init_np.items()
        }
        jax_grads = {k: jnp.asarray(v) for k, v in grads_np.items()}
        updates, state = tx.update(jax_grads, state, jax_params, learning_rate=1e-2)
        jax_params = optax.apply_updates(jax_params, updates)

        for k, p in pt_named:
            p.grad = torch.from_numpy(grads_np[k].copy())
        pt_opt.step()

    assert int(state.step) == 8
    for k, p in pt_named:
        np.testing.assert_allclose(
            np.asarray(jax_params[k]),
            p.detach().cpu().numpy(),
            rtol=2e-4,
            atol=2e-4,
        )


@pytest.mark.skipif(not TEST_PT, reason="requires PyTorch for parity check")
@pytest.mark.parametrize("shadow", [True, False])
def test_spike_guard_parity_with_torch(shadow: bool) -> None:
    """JAX spike guard matches PyTorch on finite spikes, NaN, inf, and window wrap."""
    import torch

    from deepmd.pt.optimizer.phys_muon import (
        PhysMuonOptimizer,
    )

    rng = np.random.default_rng(29)
    w0 = rng.standard_normal((8, 8)).astype(np.float32)
    jax_params = {"w": jnp.asarray(w0)}
    pt_w = torch.nn.Parameter(torch.from_numpy(w0.copy()))

    opts = {
        "momentum": 0.95,
        "weight_decay": 0.0,
        "enable_gram": False,
        "magma_muon": False,
        "start_step": 3,
        "gate": False,
        "w_fast": 0.3,
        "shadow": shadow,
        "spike_guard": 5.0,
        "spike_window": 4,
    }
    tx = build_phys_muon(**opts)
    state = tx.init(jax_params)
    pt_opt = PhysMuonOptimizer([pt_w], lr=1e-2, flash_muon=False, **opts)

    norms = [1.0, 1.05, 0.95, 25.0, float("nan"), float("inf"), 1.1, 50.0, 1.0]
    for step, gn in enumerate(norms):
        g = rng.standard_normal((8, 8)).astype(np.float32)
        if math.isnan(gn):
            g_in = np.full_like(g, np.nan)
        else:
            g_in = g
        updates, state = tx.update(
            {"w": jnp.asarray(g_in)},
            state,
            jax_params,
            learning_rate=1e-2,
            grad_norm=gn,
        )
        jax_params = optax.apply_updates(jax_params, updates)
        pt_w.grad = torch.from_numpy(g_in.copy())
        pt_opt.step(grad_norm=gn)

        if "pm_m_slow" in pt_opt.state[pt_w]:
            np.testing.assert_allclose(
                np.asarray(state.parameters[0].m_slow),
                pt_opt.state[pt_w]["pm_m_slow"].detach().cpu().numpy(),
                rtol=1e-5,
                atol=1e-5,
            )
            assert np.all(np.isfinite(np.asarray(state.parameters[0].m_slow)))
        assert int(state.spike_guard.frozen_steps) == int(
            pt_opt.param_groups[0]["pm_spike_frozen_steps"].item()
        )


def test_inactive_mask_preserves_physmuon_state() -> None:
    """Inactive parameters retain weights and complete PhysMuonParamState."""
    params = {"active_w": jnp.eye(4), "frozen_w": jnp.eye(4) * 2.0}
    tx = build_phys_muon(start_step=0, shadow=False, enable_gram=False)
    state0 = tx.init(params)
    grads = {"active_w": jnp.ones((4, 4)), "frozen_w": jnp.ones((4, 4)) * 10.0}
    active = {"active_w": jnp.asarray(True), "frozen_w": jnp.asarray(False)}
    updates, state1 = tx.update(
        grads, state0, params, learning_rate=1e-2, active=active
    )
    next_params = optax.apply_updates(params, updates)
    np.testing.assert_array_equal(
        np.asarray(next_params["frozen_w"]), np.asarray(params["frozen_w"])
    )
    assert np.any(np.asarray(updates["active_w"]) != 0.0)
    # Parameter order is sorted by dict key: active_w (0), frozen_w (1).
    frozen_before = state0.parameters[1]
    frozen_after = state1.parameters[1]
    for before, after in zip(frozen_before, frozen_after, strict=True):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))


def test_normalized_build_optimizer_jit_and_validation() -> None:
    """normalize(..., backend='jax') -> build_optimizer -> jit update works and supports budget=True."""
    cfg = {
        "model": {
            "type_map": ["H"],
            "descriptor": {"type": "se_e2_a", "sel": [2]},
            "fitting_net": {},
        },
        "training": {"numb_steps": 100, "training_data": {"systems": ["water"]}},
        "optimizer": {"type": "PhysMuon", "weight_decay": 0.03, "spike_guard": 10.0},
    }
    norm_opt = normalize(cfg, backend="jax")["optimizer"]
    models = {"water": SimpleNamespace(adam_route_patterns=lambda: [])}
    tx = build_optimizer(models, norm_opt, num_steps=100)

    class TinyModel(nnx.Module):
        def __init__(self) -> None:
            self.w = nnx.Param(jnp.eye(4, dtype=jnp.float32))
            self.b = nnx.Param(jnp.zeros((4,), dtype=jnp.float32))

    model = TinyModel()
    opt = nnx.Optimizer(model, tx, wrt=nnx.Param)

    @nnx.jit
    def step(m: TinyModel, o: nnx.Optimizer) -> None:
        grads = nnx.grad(lambda mod: jnp.sum(mod.w**2) + jnp.sum(mod.b**2))(m)
        update_optimizer(o, m, grads, learning_rate=1e-2)

    before = np.asarray(model.w[...]).copy()
    step(model, opt)
    step(model, opt)
    assert np.all(np.isfinite(np.asarray(model.w[...])))
    assert np.any(np.asarray(model.w[...]) != before)

    # budget=True builds cleanly in JAX and validates budget hyperparameters.
    cfg_budget = {
        **cfg,
        "optimizer": {
            "type": "PhysMuon",
            "budget": True,
            "budget_lam": 0.5,
            "budget_clamp": 2.0,
            "budget_beta": 0.9,
        },
    }
    tx_b = build_optimizer(
        models, normalize(cfg_budget, backend="jax")["optimizer"], num_steps=100
    )
    st_b = tx_b.init({"w": jnp.eye(4, dtype=jnp.float32)})
    assert st_b.parameters[0].budget_row.shape == (1, 4)
    assert st_b.parameters[0].budget_col.shape == (1, 4)

    # Invalid hyperparameters raise ValueError.
    with pytest.raises(ValueError, match="beta_slow"):
        build_phys_muon(beta_slow=1.0)
    with pytest.raises(ValueError, match="budget_clamp"):
        build_phys_muon(budget_clamp=0.5)
    with pytest.raises(ValueError, match="spike_window"):
        build_phys_muon(spike_window=0)


@pytest.mark.skipif(not TEST_PT, reason="requires PyTorch for parity check")
@pytest.mark.parametrize("enable_gram,shape", [(True, (6, 10)), (False, (8, 8))])
def test_budget_parity_with_torch(enable_gram: bool, shape: tuple[int, int]) -> None:
    """JAX budget pre/post-NS scaling and spike/NaN immunity match PyTorch."""
    import torch

    from deepmd.pt.optimizer.phys_muon import (
        PhysMuonOptimizer,
    )

    rng = np.random.default_rng(71)
    w0 = rng.standard_normal(shape).astype(np.float32)
    jax_params = {"w": jnp.asarray(w0)}
    pt_w = torch.nn.Parameter(torch.from_numpy(w0.copy()))

    opts = {
        "momentum": 0.95,
        "weight_decay": 0.03,
        "enable_gram": enable_gram,
        "magma_muon": False,
        "start_step": 0,
        "gate": False,
        "w_fast": 0.3,
        "shadow": True,
        "budget": True,
        "budget_lam": 0.5,
        "budget_clamp": 2.0,
        "budget_beta": 0.9,
        "spike_guard": 5.0,
        "spike_window": 3,
    }
    tx = build_phys_muon(**opts)
    state = tx.init(jax_params)
    pt_opt = PhysMuonOptimizer([pt_w], lr=1e-2, flash_muon=False, **opts)

    row_base = np.linspace(1.0, 4.0, shape[0], dtype=np.float32).reshape(1, shape[0])
    col_base = np.linspace(2.0, 5.0, shape[1], dtype=np.float32).reshape(1, shape[1])
    steps = [
        (1.0, row_base, col_base),
        (1.0, row_base * 1.5, col_base * 0.8),
        (1.0, row_base * 0.7, col_base * 1.2),
        (50.0, row_base * 100.0, col_base * 100.0),  # spike step
        (1.0, np.full_like(row_base, np.nan), col_base),  # NaN observation
        (1.0, row_base * 1.1, col_base * 0.9),
    ]
    for gn, rv, cv in steps:
        g = rng.standard_normal(shape).astype(np.float32)
        fluct = ((jnp.asarray(rv), jnp.asarray(cv), jnp.asarray(True)),)
        updates, state = tx.update(
            {"w": jnp.asarray(g)},
            state,
            jax_params,
            learning_rate=1e-2,
            grad_norm=gn,
            grad_fluctuations=fluct,
        )
        jax_params = optax.apply_updates(jax_params, updates)
        pt_w.grad = torch.from_numpy(g.copy())
        pt_opt.observe_grad_fluctuations(
            {pt_w: (torch.from_numpy(rv.copy()), torch.from_numpy(cv.copy()))}
        )
        pt_opt.step(grad_norm=gn)

    np.testing.assert_allclose(
        np.asarray(state.parameters[0].budget_row),
        pt_opt.state[pt_w]["pm_budget_row"].detach().cpu().numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(state.parameters[0].budget_col),
        pt_opt.state[pt_w]["pm_budget_col"].detach().cpu().numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(jax_params["w"]),
        pt_w.detach().cpu().numpy(),
        rtol=3e-4,
        atol=3e-4,
    )


def test_shard_map_budget_fluctuations() -> None:
    """compute_muon_grad_fluctuations matches exact cross-device variance in shard_map."""
    devices = jax.local_devices()
    if len(devices) < 2 or Version(jax.__version__) < Version("0.7.2"):
        pytest.skip("requires >= 2 JAX local devices and jax >= 0.7.2")
    from jax.sharding import (
        Mesh,
        PartitionSpec,
    )

    mesh = Mesh(np.asarray(devices[:2]), ("data",))
    params = {
        "bias": jnp.zeros((4,), dtype=jnp.float32),
        "weight": jnp.eye(4, 3, dtype=jnp.float32),
    }
    base = np.arange(1, 13, dtype=np.float32).reshape(4, 3)
    # Device 0 sees grad = base, Device 1 sees grad = 3 * base -> population var = base^2.
    stacked_g = {
        "bias": jnp.stack([jnp.ones(4), jnp.full(4, 3.0)], axis=0),
        "weight": jnp.stack([jnp.asarray(base), jnp.asarray(3.0 * base)], axis=0),
    }

    def local_fn(p_tree, g_tree):
        local_g = jax.tree.map(lambda x: x[0], g_tree)
        mean_g = jax.lax.pmean(local_g, "data")
        fluct = compute_muon_grad_fluctuations(
            local_g, mean_g, p_tree, axis_name="data"
        )
        return mean_g, fluct

    P = PartitionSpec
    mean_g, fluct = jax.jit(
        jax.shard_map(
            local_fn,
            mesh=mesh,
            in_specs=(P(), P("data")),
            out_specs=(P(), P()),
            check_vma=False,
        )
    )(params, stacked_g)

    np.testing.assert_allclose(np.asarray(mean_g["weight"]), 2.0 * base, rtol=1e-6)
    # Sorted keys: bias (0 -> None), weight (1 -> (row_var, col_var, valid)).
    assert fluct[0] is None
    row_var, col_var, valid = fluct[1]
    assert bool(valid)
    sq = (base**2).reshape(1, 4, 3)
    np.testing.assert_allclose(np.asarray(row_var), sq.mean(axis=-1), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(col_var), sq.mean(axis=-2), rtol=1e-6)


def test_zero_gradient_step0_stays_finite() -> None:
    """Zero gradient with zero initial modes must not underflow g_norm * mf_norm to NaN."""
    params = {"w": jnp.eye(4, dtype=jnp.float32)}
    tx = build_phys_muon(start_step=0, gate=True, shadow=True)
    state = tx.init(params)
    updates, state = tx.update(
        {"w": jnp.zeros((4, 4), dtype=jnp.float32)},
        state,
        params,
        learning_rate=1e-3,
    )
    assert np.all(np.isfinite(np.asarray(updates["w"])))
    assert np.isfinite(float(state.parameters[0].osc))


@pytest.mark.skipif(not TEST_PT, reason="requires PyTorch for parity check")
def test_extreme_gradient_gate_overflow_safety_and_torch_parity() -> None:
    """Extreme 1e30 and zero gradients keep rational-gate stats finite and match PyTorch."""
    import torch

    from deepmd.pt.optimizer.phys_muon import (
        PhysMuonOptimizer,
    )

    w0 = np.eye(4, dtype=np.float32)
    jax_params = {"w": jnp.asarray(w0)}
    pt_w = torch.nn.Parameter(torch.from_numpy(w0.copy()))
    opts = {
        "momentum": 0.95,
        "weight_decay": 0.0,
        "enable_gram": False,
        "magma_muon": False,
        "start_step": 0,
        "gate": True,
        "w_max": 0.3,
        "gate_beta": 0.9,
        "shadow": True,
    }
    tx = build_phys_muon(**opts)
    state = tx.init(jax_params)
    pt_opt = PhysMuonOptimizer([pt_w], lr=1e-3, flash_muon=False, **opts)

    for scale in (1e30, -1e30, 1e-15, -1e-15, 1e-45, 0.0, 1.0):
        g_np = np.full((4, 4), scale, dtype=np.float32)
        updates, state = tx.update(
            {"w": jnp.asarray(g_np)}, state, jax_params, learning_rate=1e-3
        )
        jax_params = optax.apply_updates(jax_params, updates)
        pt_w.grad = torch.from_numpy(g_np.copy())
        pt_opt.step()
        pm_st = state.parameters[0]
        assert np.all(np.isfinite(np.asarray(jax_params["w"])))
        assert np.isfinite(float(pm_st.osc))
        assert np.isfinite(float(pm_st.drift))
        np.testing.assert_allclose(
            float(pm_st.osc),
            float(pt_opt.state[pt_w]["pm_osc"].item()),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(jax_params["w"]),
            pt_w.detach().cpu().numpy(),
            rtol=2e-4,
            atol=2e-4,
        )


def test_two_device_dpa45_physmuon_budget_training() -> None:
    """End-to-end 2-device JAX DPTrainer run with DPA4.5 + PhysMuon budget=True."""
    if len(jax.local_devices()) < 2 or Version(jax.__version__) < Version("0.7.2"):
        pytest.skip("requires >= 2 JAX local devices and jax >= 0.7.2")
    import os
    import tempfile

    from deepmd.jax.entrypoints.train import (
        _build_data_system,
    )
    from deepmd.jax.train.trainer import (
        DPTrainer,
    )
    from deepmd.utils.model_preset import (
        expand_model_preset,
    )

    data_dir = (
        Path(__file__).resolve().parents[3] / "examples" / "water" / "data" / "data_0"
    )
    if not data_dir.is_dir():
        pytest.skip(f"water example data not found at {data_dir}")

    cfg = {
        "model": expand_model_preset(
            {
                "preset": "dpa4.5-nano-v20261111",
                "type_map": ["O", "H"],
                "descriptor": {"sel": 40, "seed": 1, "use_amp": False},
                "fitting_net": {"seed": 1},
                "data_stat_nbatch": 1,
            }
        ),
        "learning_rate": {
            "type": "exp",
            "decay_steps": 10,
            "start_lr": 1e-3,
            "stop_lr": 1e-5,
        },
        "loss": {"type": "ener"},
        "optimizer": {
            "type": "PhysMuon",
            "weight_decay": 0.03,
            "budget": True,
            "start_step": 0,
            "spike_guard": 10.0,
        },
        "training": {
            "training_data": {"systems": [str(data_dir)], "batch_size": 1},
            "numb_steps": 3,
            "gradient_max_norm": 5.0,
            "save_freq": 3,
            "disp_freq": 1,
            "zero_stage": 1,
            "seed": 42,
        },
    }
    cfg = normalize(cfg, backend="jax")
    with tempfile.TemporaryDirectory() as tmp:
        old = os.getcwd()
        try:
            os.chdir(tmp)
            trainer = DPTrainer(cfg)
            assert trainer._uses_per_device_budget is True
            task_model = trainer.models["Default"]
            train_data = _build_data_system(
                cfg["training"]["training_data"],
                task_model.get_rcut(),
                task_model.get_type_map(),
                42,
                batch_multiple=jax.local_device_count(),
            )
            # _prepare_batch must work before train() initializes optimizer state.
            probe_batches = [
                train_data.get_batch() for _ in range(jax.local_device_count())
            ]
            prepared_probe = trainer._prepare_batch(probe_batches, "Default")
            assert prepared_probe.inputs["atype"].shape[0] == jax.local_device_count()

            trainer.train({"Default": train_data}, {"Default": None})
            opt_state = nnx.state(trainer.optimizer, OptState)
            leaves = {
                ".".join(
                    str(getattr(k, "key", getattr(k, "name", k))) for k in path
                ): np.asarray(v)
                for path, v in jax.tree_util.tree_leaves_with_path(opt_state)
            }
            budget_inits = [v for k, v in leaves.items() if "budget_init" in k]
            budget_rows = [v for k, v in leaves.items() if "budget_row" in k]
            budget_cols = [v for k, v in leaves.items() if "budget_col" in k]
            steps = [v for k, v in leaves.items() if k.endswith(".step.value")]
            assert steps and int(steps[0]) == 3
            assert budget_inits and any(bool(v) for v in budget_inits)
            assert budget_rows and all(np.all(np.isfinite(v)) for v in budget_rows)
            assert budget_cols and all(np.all(np.isfinite(v)) for v in budget_cols)

            # An omitted budget defaults to 'auto' (True on 2-device sparse DPA-4.5),
            # whereas explicit budget=False disables the budget on restart.
            ckpt_path = str(Path(tmp) / "model.ckpt.jax")
            cfg_auto = deepcopy(cfg)
            del cfg_auto["optimizer"]["budget"]
            cfg_auto = normalize(json.loads(json.dumps(cfg_auto)), backend="jax")
            assert cfg_auto["optimizer"]["budget"] == "auto"
            trainer_auto = DPTrainer(cfg_auto, restart=ckpt_path)
            assert trainer_auto._uses_per_device_budget is True

            cfg_off = deepcopy(cfg)
            cfg_off["optimizer"]["budget"] = False
            cfg_off["training"]["numb_steps"] = 4
            cfg_off["training"]["save_freq"] = 1
            cfg_off = normalize(json.loads(json.dumps(cfg_off)), backend="jax")
            trainer_off = DPTrainer(cfg_off, restart=ckpt_path)
            assert trainer_off._uses_per_device_budget is False
            trainer_off.train({"Default": train_data}, {"Default": None})
            off_leaves = {
                ".".join(
                    str(getattr(k, "key", getattr(k, "name", k))) for k in path
                ): np.asarray(v)
                for path, v in jax.tree_util.tree_leaves_with_path(
                    nnx.state(trainer_off.optimizer, OptState)
                )
            }
            off_steps = [v for k, v in off_leaves.items() if k.endswith(".step.value")]
            assert off_steps and int(off_steps[0]) == 4

            # Restart budget=False checkpoint with budget=True and updated budget_lam.
            cfg_on = deepcopy(cfg)
            cfg_on["optimizer"]["budget"] = True
            cfg_on["optimizer"]["budget_lam"] = 0.75
            cfg_on["training"]["numb_steps"] = 5
            trainer_on = DPTrainer(cfg_on, restart=ckpt_path)
            assert trainer_on._uses_per_device_budget is True
            assert trainer_on.optimizer_params["budget_lam"] == 0.75
            trainer_on.train({"Default": train_data}, {"Default": None})
            on_leaves = {
                ".".join(
                    str(getattr(k, "key", getattr(k, "name", k))) for k in path
                ): np.asarray(v)
                for path, v in jax.tree_util.tree_leaves_with_path(
                    nnx.state(trainer_on.optimizer, OptState)
                )
            }
            on_steps = [v for k, v in on_leaves.items() if k.endswith(".step.value")]
            on_inits = [v for k, v in on_leaves.items() if "budget_init" in k]
            assert on_steps and int(on_steps[0]) == 5
            assert on_inits and any(bool(v) for v in on_inits)
        finally:
            os.chdir(old)


def test_native_restart_keeps_resolved_start_step(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Extending a native JAX checkpoint must not delay or undo the switch."""
    from deepmd.dpmodel.train import (
        DEFAULT_TASK_KEY,
        TrainingTask,
    )
    from deepmd.jax.entrypoints.train import (
        _build_data_system,
    )
    from deepmd.jax.train.trainer import (
        DPTrainer,
    )

    data_dir = tmp_path / "train"
    data_set = data_dir / "set.000"
    data_set.mkdir(parents=True)
    (data_dir / "type.raw").write_text("0 0 0\n")
    (data_dir / "nopbc").touch()
    coords = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.1, 0.0], (10, 1))
    coords[:, 3] += 0.01 * np.arange(10)
    np.save(data_set / "coord.npy", coords)
    np.save(data_set / "energy.npy", np.arange(10, dtype=float)[:, None])
    np.save(data_set / "force.npy", np.zeros_like(coords))
    cfg = normalize(
        {
            "model": {
                "type_map": ["H"],
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [4],
                    "neuron": [4],
                    "type_one_side": True,
                    "axis_neuron": 2,
                    "seed": 42,
                },
                "fitting_net": {"neuron": [4], "seed": 42},
                "data_stat_nbatch": 1,
            },
            "learning_rate": {"type": "exp", "start_lr": 1e-3},
            "loss": {"type": "ener"},
            "optimizer": {
                "type": "PhysMuon",
                "start_ratio": 0.3,
                "start_lr": None,
                "shadow": False,
                "gate": False,
                "enable_gram": False,
            },
            "training": {
                "training_data": {"systems": [str(data_dir)], "batch_size": 1},
                "numb_epoch": 1,
                "seed": 42,
            },
        },
        backend="jax",
    )

    def setup(config, restart=None):
        trainer = DPTrainer(deepcopy(config), restart=restart)
        model = trainer.models[DEFAULT_TASK_KEY]
        data = _build_data_system(
            config["training"]["training_data"],
            model.get_rcut(),
            model.get_type_map(),
            seed=42,
        )
        trainer._setup_training({DEFAULT_TASK_KEY: data}, {DEFAULT_TASK_KEY: None})
        return trainer, TrainingTask(DEFAULT_TASK_KEY, data)

    def fast_modes(trainer):
        return [
            np.asarray(value)
            for path, value in jax.tree_util.tree_leaves_with_path(
                nnx.state(trainer.optimizer, OptState)
            )
            if any(getattr(key, "key", None) == "m_fast" for key in path)
        ]

    original, task = setup(cfg)
    assert original.num_steps == 10
    for step in range(4):
        original.train_step(task, step)
        if step + 1 in (2, 4):
            original._write_checkpoint(
                tmp_path / f"model-{step + 1}.jax", step=step + 1
            )

    cfg["training"]["numb_epoch"] = 2
    caplog.clear()
    for saved_step in (2, 4):
        resumed, task = setup(cfg, restart=str(tmp_path / f"model-{saved_step}.jax"))
        assert "continues with the optimizer settings" not in caplog.text
        assert resumed.num_steps == 20
        assert resumed.start_step == saved_step
        for step in (2, 3) if saved_step == 2 else (4,):
            before = fast_modes(resumed)
            assert before
            resumed.train_step(task, step)
            changed = any(
                not np.array_equal(old, new)
                for old, new in zip(before, fast_modes(resumed), strict=True)
            )
            assert changed == (step >= 3)
        assert resumed.optimizer_params["start_step"] == 3
