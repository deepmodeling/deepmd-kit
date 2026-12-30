# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for TensorFlow 2 training internals."""

import importlib
import os
from contextlib import (
    nullcontext,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from typing import (
    Any,
    ClassVar,
)
from unittest.mock import (
    call,
    patch,
)

import numpy as np
import pytest

if os.environ.get("DP_TEST_TF2_ONLY") != "1":
    pytest.skip(
        "TF2 tests require DP_TEST_TF2_ONLY=1",
        allow_module_level=True,
    )

from deepmd.dpmodel.loss import (
    EnergyLoss,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
    TrainEntrypointOptions,
    TrainingTask,
)
from deepmd.tf2.common import (
    to_tf_tensor,
    wrap_tensor,
)
from deepmd.tf2.entrypoints.train import (
    TF2TrainEntrypoint,
)
from deepmd.tf2.env import (
    tf,
)
from deepmd.tf2.model.base_model import (
    forward_common_atomic,
)
from deepmd.tf2.model.model import (
    get_model,
)
from deepmd.tf2.train.trainer import (
    Trainer,
)
from deepmd.tf2.utils.jit import (
    default_jit_compile,
)
from deepmd.tf2.utils.multi_task import (
    apply_shared_links,
    preprocess_shared_params,
)
from source.tests.common.stat_file import (
    assert_energy_stat_cache_round_trip,
    energy_model_params,
    energy_stat_sample,
)

pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:.*__init__ missing .*:DeprecationWarning:gast\\.astn"
    ),
    pytest.mark.timeout(60),
]


class _LinearModel(tf.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = tf.Variable(2.0, dtype=tf.float64)

    def get_min_nbor_dist(self) -> None:
        return None

    def call(
        self,
        coord: Any,
        atype: Any,
        *,
        box: Any = None,
        fparam: Any = None,
        aparam: Any = None,
        charge_spin: Any = None,
    ) -> dict[str, Any]:
        del atype, box, fparam, aparam, charge_spin
        return {"prediction": coord * self.weight}


class _SquaredLoss:
    label_requirement: ClassVar[list[Any]] = []

    def __call__(
        self,
        *,
        learning_rate: Any,
        natoms: Any,
        model_dict: dict[str, Any],
        label_dict: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        del learning_rate
        diff = model_dict["prediction"] - label_dict["target"]
        loss = tf.reduce_mean(tf.square(diff))
        return loss, {
            "rmse": tf.sqrt(loss),
            "natoms": natoms,
            "l2_regularization": tf.constant(100.0, dtype=tf.float64),
        }


class _CountingAtomicModel:
    def __init__(self) -> None:
        self.calls = 0

    def forward_common_atomic(
        self,
        extended_coord: Any,
        extended_atype: Any,
        nlist: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del extended_atype, nlist, kwargs
        self.calls += 1
        coord = to_tf_tensor(extended_coord)
        return {"energy": wrap_tensor(tf.reduce_sum(coord * coord, axis=-1)[..., None])}


class _FakeEnergyModel:
    def __init__(self) -> None:
        self.atomic_model = _CountingAtomicModel()

    def atomic_output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    "energy",
                    [1],
                    reducible=True,
                    r_differentiable=True,
                )
            ]
        )


class _FakeVirialEnergyModel(_FakeEnergyModel):
    def atomic_output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    "energy",
                    [1],
                    reducible=True,
                    r_differentiable=True,
                    c_differentiable=True,
                )
            ]
        )


def _make_minimal_trainer() -> tuple[Trainer, _LinearModel]:
    trainer = object.__new__(Trainer)
    model = _LinearModel()
    trainer.models = {DEFAULT_TASK_KEY: model}
    trainer.losses = {DEFAULT_TASK_KEY: _SquaredLoss()}
    trainer.optimizer = tf.keras.optimizers.SGD(learning_rate=0.0)
    build = getattr(trainer.optimizer, "build", None)
    if callable(build):
        build(model.trainable_variables)
    trainer.gradient_max_norm = 0.0
    trainer.step = tf.Variable(0, dtype=tf.int64, trainable=False)
    trainer._compiled_train_steps = {}
    trainer._compiled_eval_steps = {}
    return trainer, model


def test_tf2_energy_cache_round_trip_uses_fitting_outputs_only(
    tmp_path: Path,
) -> None:
    assert_energy_stat_cache_round_trip(
        lambda: get_model(energy_model_params()),
        tmp_path / "stat.hdf5",
    )


def test_forward_common_atomic_reuses_taped_atomic_forward() -> None:
    model = _FakeEnergyModel()
    coord = tf.constant(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
        dtype=tf.float64,
    )

    result = forward_common_atomic(
        model,
        wrap_tensor(coord),
        tf.constant([[0, 1]], dtype=tf.int32),
        tf.constant([[[0], [1]]], dtype=tf.int32),
    )

    assert model.atomic_model.calls == 1
    np.testing.assert_allclose(
        to_tf_tensor(result["energy_redu"]).numpy(),
        [[91.0]],
    )
    np.testing.assert_allclose(
        to_tf_tensor(result["energy_derv_r"]).numpy(),
        (-2.0 * coord[:, :, tf.newaxis, :]).numpy(),
    )


def test_forward_common_atomic_scalar_output_avoids_batch_jacobian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeEnergyModel()
    coord = tf.constant(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
        dtype=tf.float64,
    )

    def fail_batch_jacobian(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("scalar output should use tape.gradient")

    monkeypatch.setattr(tf.GradientTape, "batch_jacobian", fail_batch_jacobian)

    result = forward_common_atomic(
        model,
        wrap_tensor(coord),
        tf.constant([[0, 1]], dtype=tf.int32),
        tf.constant([[[0], [1]]], dtype=tf.int32),
    )

    np.testing.assert_allclose(
        to_tf_tensor(result["energy_derv_r"]).numpy(),
        (-2.0 * coord[:, :, tf.newaxis, :]).numpy(),
    )


def test_forward_common_atomic_can_skip_virial_derivative() -> None:
    model = _FakeVirialEnergyModel()
    coord = tf.constant(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
        dtype=tf.float64,
    )

    result = forward_common_atomic(
        model,
        wrap_tensor(coord),
        tf.constant([[0, 1]], dtype=tf.int32),
        tf.constant([[[0], [1]]], dtype=tf.int32),
        do_deriv_c=False,
    )

    np.testing.assert_allclose(
        to_tf_tensor(result["energy_derv_r"]).numpy(),
        (-2.0 * coord[:, :, tf.newaxis, :]).numpy(),
    )
    assert result["energy_derv_c"] is None
    assert result["energy_derv_c_redu"] is None


def test_model_call_from_call_lower_uses_tf2_native_communicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_model_module = importlib.import_module("deepmd.tf2.model.make_model")
    captured: dict[str, Any] = {}

    def fake_communicate(
        model_ret: dict[str, Any],
        model_output_def: ModelOutputDef,
        mapping: Any,
        do_atomic_virial: bool = False,
    ) -> dict[str, Any]:
        captured["model_ret_is_tensor"] = all(
            value is None or isinstance(value, tf.Tensor)
            for value in model_ret.values()
        )
        captured["mapping_is_tensor"] = isinstance(mapping, tf.Tensor)
        captured["do_atomic_virial"] = do_atomic_virial
        captured["model_output_def"] = model_output_def
        return {
            "energy": model_ret["energy"],
            "energy_redu": tf.reduce_sum(model_ret["energy"], axis=1),
        }

    monkeypatch.setattr(
        make_model_module,
        "communicate_extended_output",
        fake_communicate,
    )

    def call_lower(
        extended_coord: Any,
        extended_atype: Any,
        nlist: Any,
        mapping: Any,
        *,
        fparam: Any = None,
        aparam: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del extended_coord, nlist, mapping, fparam, aparam
        captured["lower_kwargs"] = kwargs
        atype = to_tf_tensor(extended_atype)
        assert atype is not None
        return {
            "energy": tf.ones(
                tf.concat([tf.shape(atype), tf.constant([1], dtype=tf.int32)], axis=0),
                dtype=tf.float64,
            )
        }

    model_output_def = ModelOutputDef(
        FittingOutputDef(
            [
                OutputVariableDef(
                    "energy",
                    [1],
                    reducible=True,
                    r_differentiable=True,
                )
            ]
        )
    )

    result = make_model_module.model_call_from_call_lower(
        call_lower=call_lower,
        rcut=1.0,
        sel=[1],
        mixed_types=False,
        model_output_def=model_output_def,
        coord=tf.constant([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]], dtype=tf.float64),
        atype=tf.constant([[0, 0]], dtype=tf.int32),
        box=None,
        fparam=None,
        aparam=None,
        pass_lower_kwargs=True,
    )

    assert captured == {
        "model_ret_is_tensor": True,
        "mapping_is_tensor": True,
        "do_atomic_virial": False,
        "model_output_def": model_output_def,
        "lower_kwargs": {
            "nlist_is_formatted": True,
            "do_atomic_virial": False,
            "do_deriv_c": True,
            "charge_spin": None,
        },
    }
    assert isinstance(to_tf_tensor(result["energy_redu"]), tf.Tensor)


def test_model_call_from_call_lower_reshapes_coord_corr_for_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_model_module = importlib.import_module("deepmd.tf2.model.make_model")
    captured: dict[str, Any] = {}

    def fake_communicate(
        model_ret: dict[str, Any],
        model_output_def: ModelOutputDef,
        mapping: Any,
        do_atomic_virial: bool = False,
    ) -> dict[str, Any]:
        del model_output_def, mapping, do_atomic_virial
        return model_ret

    monkeypatch.setattr(
        make_model_module,
        "communicate_extended_output",
        fake_communicate,
    )

    def call_lower(
        extended_coord: Any,
        extended_atype: Any,
        nlist: Any,
        mapping: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del extended_coord, nlist, mapping
        captured["extended_coord_corr"] = kwargs["extended_coord_corr"]
        atype = to_tf_tensor(extended_atype)
        assert atype is not None
        return {
            "energy": tf.ones(
                tf.concat([tf.shape(atype), tf.constant([1], dtype=tf.int32)], axis=0),
                dtype=tf.float64,
            )
        }

    model_output_def = ModelOutputDef(
        FittingOutputDef(
            [
                OutputVariableDef(
                    "energy",
                    [1],
                    reducible=True,
                    r_differentiable=True,
                )
            ]
        )
    )

    make_model_module.model_call_from_call_lower(
        call_lower=call_lower,
        rcut=1.0,
        sel=[1],
        mixed_types=False,
        model_output_def=model_output_def,
        coord=tf.constant([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]], dtype=tf.float64),
        atype=tf.constant([[0, 0]], dtype=tf.int32),
        box=None,
        fparam=None,
        aparam=None,
        do_deriv_c=True,
        coord_corr_for_virial=tf.constant(
            [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
            dtype=tf.float64,
        ),
        pass_lower_kwargs=True,
    )

    np.testing.assert_allclose(
        to_tf_tensor(captured["extended_coord_corr"]).numpy(),
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
    )


def test_energy_call_and_lower_match_force_finite_difference() -> None:
    """The upper and raw neighbor-list calls give the energy gradient."""
    params = energy_model_params()
    params["descriptor"]["seed"] = 7
    params["fitting_net"]["seed"] = 13
    model = get_model(params)
    sample = energy_stat_sample()[0]
    coord = sample["coord"][:1]
    atype = tf.constant([[0, 1]], dtype=tf.int32)
    fields = {key: sample[key][:1] for key in ("fparam", "aparam")}
    upper = model.call(coord, atype, **fields)
    lower = model.call_lower(
        coord,
        atype,
        tf.constant([[[1], [0]]], dtype=tf.int64),
        mapping=tf.constant([[0, 1]], dtype=tf.int64),
        **fields,
    )
    for name in ("energy", "virial"):
        np.testing.assert_allclose(upper[name], lower[name])
    np.testing.assert_allclose(upper["force"], lower["extended_force"])

    step = 1e-5
    delta = np.zeros_like(coord)
    delta[0, 1, 0] = step
    plus = np.asarray(model.call(coord + delta, atype, **fields)["energy"])
    minus = np.asarray(model.call(coord - delta, atype, **fields)["energy"])
    force = np.asarray(upper["force"])[0, 1, 0]
    assert abs(force) > 1e-8
    np.testing.assert_allclose(force, (minus - plus).item() / (2 * step), rtol=1e-6)


def test_prepare_lower_inputs_folds_in_pair_exclusion() -> None:
    """Only the excluded cross-type neighbors disappear before execution."""
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )
    from deepmd.tf2.model.make_model import (
        prepare_lower_inputs,
    )

    coord = tf.constant([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=tf.float64)
    atype = tf.constant([[0, 1]], dtype=tf.int32)
    kwargs = {
        "rcut": 6.0,
        "sel": [10, 10],
        "mixed_types": False,
        "coord": coord,
        "atype": atype,
        "box": None,
        "fparam": None,
        "aparam": None,
    }

    nlist_base = np.asarray(prepare_lower_inputs(**kwargs)[2])
    assert (nlist_base >= 0).any()

    pair_excl = PairExcludeMask(2, [[0, 1]])
    nlist_excl = np.asarray(prepare_lower_inputs(pair_excl=pair_excl, **kwargs)[2])
    assert (nlist_excl == -1).all()


def test_training_energy_call_only_computes_requested_frame_virial() -> None:
    trainer = object.__new__(Trainer)
    trainer.models = {DEFAULT_TASK_KEY: get_model(energy_model_params())}
    sample = energy_stat_sample()[0]
    inputs = {key: sample[key] for key in ("coord", "atype", "fparam", "aparam")}
    labels = {"virial": tf.zeros((2, 9), dtype=tf.float64)}
    outputs = trainer._call_model(
        DEFAULT_TASK_KEY, inputs, label_dict=labels, do_virial=True, training=False
    )
    assert outputs["virial"].shape == (2, 9)
    assert "atom_virial" not in outputs
    skipped = trainer._call_model(
        DEFAULT_TASK_KEY, inputs, label_dict=labels, do_virial=False, training=False
    )
    assert skipped["virial"] is labels["virial"]
    np.testing.assert_allclose(outputs["force"], skipped["force"])


def test_compiled_train_step_is_tf_function_and_updates_model() -> None:
    trainer, model = _make_minimal_trainer()
    compiled = trainer._make_compiled_train_step(DEFAULT_TASK_KEY)

    assert hasattr(compiled, "get_concrete_function")
    more_loss = compiled(
        {
            "coord": tf.constant([[1.0]], dtype=tf.float64),
            "atype": tf.constant([[0]], dtype=tf.int32),
        },
        {"target": tf.constant([[0.0]], dtype=tf.float64)},
        tf.constant(1.0, dtype=tf.float64),
        tf.constant(0.1, dtype=tf.float64),
        tf.constant(1, dtype=tf.int64),
        True,
    )

    np.testing.assert_allclose(model.weight.numpy(), 1.6)
    assert int(trainer.step.numpy()) == 1
    assert more_loss["rmse"].numpy() == 2.0


def test_compiled_eval_step_returns_python_floats_without_l2_terms() -> None:
    trainer, model = _make_minimal_trainer()

    result = trainer._compiled_eval_step(
        DEFAULT_TASK_KEY,
        {
            "coord": tf.constant([[2.0]], dtype=tf.float64),
            "atype": tf.constant([[0]], dtype=tf.int32),
        },
        {"target": tf.constant([[1.0]], dtype=tf.float64)},
        tf.constant(3.0, dtype=tf.float64),
        tf.constant(0.1, dtype=tf.float64),
        True,
    )

    np.testing.assert_allclose(model.weight.numpy(), 2.0)
    assert result == {"rmse": 3.0, "natoms": 3.0}


def test_compiled_train_step_is_cached_per_task() -> None:
    trainer = object.__new__(Trainer)
    trainer._compiled_train_steps = {}
    calls: list[str] = []

    def make_compiled_step(task_key: str) -> Any:
        calls.append(task_key)

        def compiled_step(*args: Any) -> dict[str, Any]:
            del args
            return {"task": task_key}

        return compiled_step

    trainer._make_compiled_train_step = make_compiled_step

    assert trainer._compiled_train_step("a", {}, {}, 1.0, 0.1, 1, True)["task"] == "a"
    assert trainer._compiled_train_step("a", {}, {}, 1.0, 0.1, 2, True)["task"] == "a"
    assert trainer._compiled_train_step("b", {}, {}, 1.0, 0.1, 1, True)["task"] == "b"
    assert calls == ["a", "b"]


def test_default_jit_compile_reads_dp_jit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DP_JIT", raising=False)
    assert default_jit_compile() is False

    monkeypatch.setenv("DP_JIT", "1")
    assert default_jit_compile() is True


def test_compiled_steps_do_not_jit_whole_train_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer, _ = _make_minimal_trainer()
    monkeypatch.setenv("DP_JIT", "1")
    with patch.object(tf, "function", wraps=tf.function) as compile_fn:
        trainer._make_compiled_train_step(DEFAULT_TASK_KEY)
        trainer._make_compiled_eval_step(DEFAULT_TASK_KEY)
    assert compile_fn.call_args_list == [call(reduce_retracing=True)] * 2


def test_tf2_formatted_lower_compilation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DP_JIT", raising=False)
    with patch.object(tf, "function", wraps=tf.function) as compile_fn:
        model = get_model(energy_model_params())
        compile_fn.assert_not_called()
        model.set_enable_compile(True)
        compile_fn.assert_called_once_with(
            model._call_common_lower_formatted, reduce_retracing=True, jit_compile=True
        )

    monkeypatch.setenv("DP_JIT", "1")
    with patch.object(tf, "function", wraps=tf.function) as compile_fn:
        model = get_model(energy_model_params())
        compile_fn.assert_called_once_with(
            model._call_common_lower_formatted, reduce_retracing=True, jit_compile=True
        )


def test_trainer_applies_enable_compile_to_models() -> None:
    trainer = object.__new__(Trainer)
    calls: list[tuple[str, bool]] = []

    class FakeModel:
        def __init__(self, key: str) -> None:
            self.key = key

        def set_enable_compile(self, enable_compile: bool) -> None:
            calls.append((self.key, enable_compile))

    trainer.enable_compile = True
    trainer.models = {
        "a": FakeModel("a"),
        "b": FakeModel("b"),
    }

    Trainer._configure_model_compile(trainer)

    assert calls == [("a", True), ("b", True)]


def test_prepared_step_uses_enable_compile_and_model_capability() -> None:
    trainer = object.__new__(Trainer)
    trainer.enable_compile = True
    trainer.losses = {
        "se": EnergyLoss(starter_learning_rate=1.0),
        "tensor": object(),
        "plain": object(),
    }
    trainer.models = {
        "se": SimpleNamespace(call_common_lower=lambda: None),
        "tensor": SimpleNamespace(_call_common_lower_formatted=lambda: None),
        "plain": SimpleNamespace(),
    }

    assert Trainer._use_prepared_step(trainer, "se") is True
    assert Trainer._use_prepared_step(trainer, "tensor") is True
    assert Trainer._use_prepared_step(trainer, "plain") is False

    trainer.enable_compile = False

    assert Trainer._use_prepared_step(trainer, "se") is False


def test_shared_fitting_uses_final_weighted_stats_and_task_local_bias() -> None:
    params = energy_model_params()
    config, links = preprocess_shared_params(
        {
            "shared_dict": params,
            "model_dict": {
                key: {name: name for name in params} for key in ("a", "b", "c")
            },
        }
    )
    models = {key: get_model(model) for key, model in config["model_dict"].items()}
    for index, model in enumerate(models.values()):
        sample = energy_stat_sample()
        sample[0]["fparam"] += index
        model.get_fitting_net().compute_input_stats(sample)
    apply_shared_links(
        models, links, model_key_prob_map={"a": 0.25, "b": 0.25, "c": 0.5}
    )
    base = models["a"].get_fitting_net()
    for key in ("b", "c"):
        fit = models[key].get_fitting_net()
        assert fit.nets is base.nets
        assert fit.bias_atom_e is not base.bias_atom_e
        assert models[key].get_descriptor() is models["a"].get_descriptor()
        np.testing.assert_allclose(to_tf_tensor(fit.fparam_avg).numpy(), [3.25])
    apply_shared_links(models, links, resume=True)
    np.testing.assert_allclose(to_tf_tensor(base.fparam_avg).numpy(), [3.25])


def test_train_step_passes_float_natoms_to_compiled_step() -> None:
    trainer = object.__new__(Trainer)
    trainer.lr_schedule = SimpleNamespace(value=lambda step: 0.25)
    trainer.get_data = lambda *, is_train, task_key: ({}, {}, 7)
    trainer._write_tensorboard_step = lambda *args, **kwargs: None
    captured: dict[str, Any] = {}

    def compiled_train_step(
        task_key: str,
        input_dict: dict[str, Any],
        label_dict: dict[str, Any],
        natoms: Any,
        cur_lr: Any,
        next_step: Any,
        do_virial: bool,
    ) -> dict[str, Any]:
        del task_key, input_dict, label_dict
        captured["natoms"] = natoms
        captured["cur_lr"] = cur_lr
        captured["next_step"] = next_step
        captured["do_virial"] = do_virial
        return {"rmse": tf.constant(1.0, dtype=tf.float64)}

    trainer._compiled_train_step = compiled_train_step

    result = Trainer.train_step(
        trainer,
        TrainingTask(DEFAULT_TASK_KEY, SimpleNamespace()),
        4,
    )

    assert captured["cur_lr"].numpy() == trainer.learning_rate(result.step) == 0.25
    assert captured["natoms"].dtype == tf.float64
    assert captured["natoms"].numpy() == 7.0
    assert captured["cur_lr"].dtype == tf.float64
    assert captured["next_step"].dtype == tf.int64
    assert captured["next_step"].numpy() == 5
    assert captured["do_virial"] is True


def test_batch_needs_virial_handles_numpy_find_flags() -> None:
    trainer = object.__new__(Trainer)
    trainer.losses = {
        DEFAULT_TASK_KEY: EnergyLoss(
            starter_learning_rate=1.0,
            start_pref_v=1.0,
            limit_pref_v=1.0,
        )
    }

    assert (
        Trainer._batch_needs_virial(
            trainer,
            DEFAULT_TASK_KEY,
            {"find_virial": np.asarray([False, True])},
        )
        is True
    )
    assert (
        Trainer._batch_needs_virial(
            trainer,
            DEFAULT_TASK_KEY,
            {"find_virial": np.asarray([False])},
        )
        is False
    )


def test_tensorboard_step_writes_tensors_without_float_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSummaryWriter:
        def __init__(self) -> None:
            self.flushes = 0

        def as_default(self) -> Any:
            return nullcontext()

        def flush(self) -> None:
            self.flushes += 1

    scalar_calls = []

    def fake_summary_scalar(
        name: str,
        data: Any,
        *,
        step: Any = None,
        description: Any = None,
    ) -> bool:
        del description
        scalar_calls.append((name, data, step))
        return True

    trainer = object.__new__(Trainer)
    trainer.summary_writer = FakeSummaryWriter()
    trainer.tensorboard_freq = 1
    trainer.multi_task = False
    monkeypatch.setattr(tf.summary, "scalar", fake_summary_scalar)

    def fail_if_float_sync_is_used(more_loss: dict[str, Any]) -> dict[str, float]:
        del more_loss
        raise AssertionError("tensorboard path should not convert tensors to floats")

    trainer._more_loss_to_float = fail_if_float_sync_is_used

    Trainer._write_tensorboard_step(
        trainer,
        DEFAULT_TASK_KEY,
        display_step=1,
        learning_rate=0.1,
        more_loss={
            "rmse": tf.constant(1.0, dtype=tf.float64),
            "l2_regularization": tf.constant(2.0, dtype=tf.float64),
        },
    )

    assert [call[0] for call in scalar_calls] == ["learning_rate", "train/rmse"]
    assert scalar_calls[0][1].dtype == tf.float64
    assert scalar_calls[0][1].numpy() == 0.1
    assert scalar_calls[0][2] == 1
    assert scalar_calls[1][1].dtype == tf.float64
    assert scalar_calls[1][1].numpy() == 1.0
    assert scalar_calls[1][2] == 1
    assert trainer.summary_writer.flushes == 1


def test_train_entrypoint_builds_data_without_descriptor_rcut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[dict[str, Any], Any, Any, Any]] = []
    trainer_calls: list[dict[str, Any]] = []

    class FakeData:
        type_map: ClassVar[list[str]] = ["O", "H"]

        def print_summary(self, *args: Any) -> None:
            pass

    def fake_get_data(
        params: dict[str, Any],
        rcut: Any,
        type_map: Any,
        optional_type_map: Any,
    ) -> FakeData:
        calls.append((params, rcut, type_map, optional_type_map))
        return FakeData()

    class FakeTrainer:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            trainer_calls.append({"args": args, "kwargs": kwargs})

        def run(self) -> None:
            trainer_calls[-1]["ran"] = True

    module = importlib.import_module(TF2TrainEntrypoint.__module__)
    monkeypatch.setattr(module, "get_data", fake_get_data)
    monkeypatch.setattr(module, "DPTrainer", FakeTrainer)

    config = {
        "model": {"type_map": ["O", "H"]},
        "training": {
            "training_data": {"systems": ["train"]},
            "validation_data": {"systems": ["valid"]},
            "numb_steps": 1,
        },
    }

    TF2TrainEntrypoint().run_training(
        config,
        TrainEntrypointOptions(input_file="input.json"),
        neighbor_stat=0.5,
    )

    assert calls == [
        ({"systems": ["train"]}, None, ["O", "H"], None),
        ({"systems": ["valid"]}, None, ["O", "H"], None),
    ]
    assert trainer_calls[-1]["ran"] is True
    assert trainer_calls[-1]["kwargs"]["min_nbor_dist"] == 0.5
