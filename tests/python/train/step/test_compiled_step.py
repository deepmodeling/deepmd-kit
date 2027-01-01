# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.execution.compile.state import (
    slot_values,
    state_signature,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.sampling.plan import rng as sampling_rng
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
    WATER_TRAIN,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.npy import (
    _create_small_system,
    _generate_random_data_dir,
)
from tests.cases.training.config import (
    _BRIDGED_MODEL,
    _DESCRIPTOR_DPA1_NO_ATTN,
    _MODEL_DPA4,
)
from tests.cases.training.multitask import (
    _descriptor_dpa1,
    _descriptor_se_e2_a,
    _make_multitask_config,
)
from tests.support.training.compiled import (
    assert_compiled_predictions_match,
    assert_compiled_training_matches_eager,
    compare_training_step,
    paired_trainers,
)


@pytest.mark.parametrize("shared", ["descriptor", "fitting", "embedding", "both"])
def test_compile_multitask_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: str
) -> None:
    """Shared components admit a common cache with separate traces for aliases."""
    monkeypatch.chdir(tmp_path)
    descriptor = (
        {**_descriptor_dpa1, "attn_layer": 0}
        if shared == "embedding"
        else _descriptor_se_e2_a
    )
    config = _make_multitask_config(
        descriptor,
        share_fitting=shared != "descriptor",
        numb_steps=6 if shared in ("both", "embedding") else 2,
    )
    model = config["model"]
    if shared == "both":
        # Frozen weights are task inputs. The first task supplies the same
        # tensor twice, while the second needs two independent values.
        for seed in (1, 2, 3):
            model["shared_dict"][f"frozen_{seed}"] = {
                **descriptor,
                "trainable": False,
                "seed": seed,
            }
        for branch, pair in zip(
            model["model_dict"].values(), [(1, 1), (2, 3)], strict=True
        ):
            branch["descriptor"] = {
                "type": "hybrid",
                "list": ["my_descriptor", *(f"frozen_{i}" for i in pair)],
            }
    elif shared == "embedding":
        model["model_dict"]["model_2"]["descriptor"] = "my_descriptor:1"
    elif shared == "fitting":
        # The same readout must respect different task-local neighbor limits.
        model["model_dict"]["model_2"]["descriptor"] = {
            **_descriptor_se_e2_a,
            "sel": [4, 8],
            "rcut_smth": 0.30,
            "rcut": 2.50,
            "seed": 2,
        }
    for loss in config["loss_dict"].values():
        loss.update(
            start_pref_v=1.0, limit_pref_v=1.0, start_pref_ae=1.0, limit_pref_ae=1.0
        )

    tasks = config["training"]["data_dict"]
    if shared in ("both", "embedding"):
        # The first batch size coincides with dim_case_embd. The shared
        # trace must broadcast each task's own code at both batch sizes.
        for index, (key, task) in enumerate(tasks.items(), start=1):
            systems = [f"{key}_6", f"{key}_4"]
            for offset, natoms in enumerate((6, 4), start=1):
                _generate_random_data_dir(
                    systems[offset - 1],
                    atom_types=[i % 2 for i in range(natoms)],
                    nframes=4,
                    seed=10 * index + offset,
                )
            task["training_data"].update(systems=systems, batch_size=[2, 3])
            task["validation_data"]["systems"] = systems[:1]
        sequence = [(0, 2, 6), (1, 3, 4), (0, 2, 6)]
    else:
        sequence = [(0, 1, np.loadtxt(Path(WATER_TRAIN) / "type.raw").size)]

    with paired_trainers(config) as (eager, compiled):
        first, second = (task.executor for task in compiled.tasks.values())
        shared_cache = first._graphs is second._graphs
        assert shared_cache == (shared == "both")
        if shared == "embedding":
            left, right = (
                task.model.get_descriptor() for task in compiled.tasks.values()
            )
            aliases = set(left.parameters()).intersection(right.parameters())
            assert aliases and aliases == set(left.type_embedding.parameters())
        if shared != "descriptor":
            for task in compiled.tasks.values():
                assert task.model.get_fitting_net().case_embd.shape == (2,)

        layouts = {
            key: state_signature(slot_values(task.executor._slots))
            for key, task in compiled.tasks.items()
        }
        for system, nframes, natoms in sequence:
            for key in tasks:
                with patch.object(sampling_rng, "choice", return_value=system):
                    inputs, labels = eager.next_batch(is_train=True, task_key=key)
                assert inputs["atype"].shape == (nframes, natoms)
                assert not labels["find_virial"] and not labels["find_atom_ener"]
                compare_training_step(compiled, eager, inputs, labels, task_key=key)
                executor = compiled.tasks[key].executor
                assert state_signature(slot_values(executor._slots)) == layouts[key]

        if shared == "both":
            tied, split = first._graphs
            assert tied._replace(state=split.state) == split
            assert [slot[1:] for slot in tied.state] == [
                slot[1:] for slot in split.state
            ]
            assert len({slot[0] for slot in tied.state}) < len(
                {slot[0] for slot in split.state}
            )
            assert first._graphs[tied] is not second._graphs[split]


def test_compiled_bridge_records_contacts(water: dict) -> None:
    """The compiled composition records contacts outside its learned energy graph."""
    water["model"] = copy.deepcopy(_BRIDGED_MODEL)
    # The clamp needs contacts from three distinct frames to establish its edge.
    water["training"].update(numb_steps=3, enable_compile=True)
    config, _ = resolve_training(water)
    trainer = Trainer(config)
    task = trainer.tasks["Default"]
    clamp = task.model.atomic_model.models[0].descriptor.contact_clamp
    with torch.no_grad():
        clamp.edges[:2, :2] = 10.0
    trainer.run()
    assert task.executor._graphs
    # Only O-H contacts fall below the covalent start in these water frames.
    assert torch.isfinite(clamp.contacts[0, 1]).all()
    assert (clamp.edges[:2, :2] < 10.0).all()
    torch.testing.assert_close(clamp.edges[0, 1], clamp.contacts[0, 1, -1])
    assert clamp.edges[0, 1] < 1.2


def test_compiled_zbl(water: dict) -> None:
    """Compiled switching derivatives and continuation use the archived table."""
    water["model"] = se_a_water_model()
    table = Path("water.table")
    table.write_bytes(Path(SYNTHETIC_THREE_TYPE_TABLE).read_bytes())
    water["model"].update(
        type_map=["O", "H", "B"],
        use_srtab=str(table),
        smin_alpha=0.1,
        sw_rmin=0.2,
        sw_rmax=1.3,
        descriptor=copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN),
    )
    water["loss"].update(start_pref_v=1.0, limit_pref_v=1.0)
    water["training"].update(numb_steps=2, save_freq=1)
    with paired_trainers(water) as (eager, compiled):
        assert_compiled_training_matches_eager(
            compiled, eager, *eager.next_batch(), outputs=("energy", "force", "virial")
        )
        compiled.run()

    table.unlink()
    water["training"].update(
        enable_compile=True, save_ckpt="resume", disp_file="resume.out"
    )
    source = TrainingSource.load(restart_model="model.ckpt-1.pt")
    with closing(Trainer(*resolve_training(water, source))) as resumed:
        assert resumed.start_step == 1
        resumed.run()
        torch.testing.assert_close(
            resumed.tasks["Default"].model.state_dict(),
            compiled.tasks["Default"].model.state_dict(),
        )
        torch.testing.assert_close(
            resumed.optimizer.state_dict()["state"],
            compiled.optimizer.state_dict()["state"],
        )


def test_compiled_silu_validation(water: dict) -> None:
    """Validation preserves SiLU energy derivatives without retaining gradients."""
    water["model"] = se_a_water_model()
    water["loss"].update(start_pref_v=1.0, limit_pref_v=1.0)
    water["model"]["descriptor"]["activation_function"] = "silu"
    water["model"]["fitting_net"]["activation_function"] = "silu"
    water["validating"] = {"compiled_infer": True}
    with paired_trainers(water) as (eager, compiled):
        eager.wrapper.eval()
        compiled.wrapper.eval()
        inputs, labels = eager.next_batch()
        reference = forward_graph(eager.tasks["Default"].model, **inputs)
        task = compiled.tasks["Default"]
        compiled.wrapper(**inputs, cur_lr=1.0, label=labels)
        evaluate = task.validation_evaluator
        assert evaluate.executor._graphs and not task.executor._graphs
        types = inputs["atype"]
        box = inputs.get("box")
        frames = AtomicFrames(
            inputs["coord"].reshape(*types.shape, 3),
            types,
            pbc=box is not None,
            cell=box.reshape(-1, 3, 3) if box is not None else None,
        )
        actual = evaluate(frames)
        assert not any(value.requires_grad for value in actual.values())
        assert_compiled_predictions_match(
            {name: value.reshape_as(reference[name]) for name, value in actual.items()},
            {name: reference[name] for name in actual},
            outputs=("energy", "force", "virial"),
        )


@pytest.mark.parametrize(
    "descriptor",
    [
        {"l_schedule": [1, 1]},
        {
            "rcut": [3.0, 4.0],
            "l_schedule": [1, 2],
            "mixing_layers": [1, 2],
            "density_floor": 8.0,
            "readout_norm": True,
            "parity": True,
        },
    ],
    ids=["dpa4", "dpa45"],
)
def test_compiled_dpa4_gradients(water: dict, descriptor: dict) -> None:
    """Compare both scalar readout and varying block schedules through the force loss."""
    model = copy.deepcopy(_MODEL_DPA4)
    model["descriptor"].update(descriptor, so3_readout="mlp", precision="float64")
    model["fitting_net"]["precision"] = "float64"
    water["model"] = model
    water["loss"].update(
        start_pref_v=1.0, limit_pref_v=1.0, start_pref_ae=1.0, limit_pref_ae=1.0
    )
    with paired_trainers(water) as (eager, compiled):
        assert_compiled_training_matches_eager(compiled, eager, *eager.next_batch())


@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_compiled_batch_shapes(water: dict, descriptor: str) -> None:
    """Reuse one executor cache entry across changes of frame, node and edge count."""
    water["model"] = se_a_water_model()
    _create_small_system("small")
    training = water["training"]["training_data"]
    training["systems"].append("small")
    training["batch_size"] = "auto"
    water["loss"].update(
        start_pref_v=1.0, limit_pref_v=1.0, start_pref_ae=1.0, limit_pref_ae=1.0
    )
    if descriptor == "dpa1":
        water["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
        water["training"]["neighbor_graph_method"] = "dense"
        water["loss"].update(loss_func="mae", f_use_norm=True)

    with paired_trainers(water) as (eager, compiled):
        shapes = []
        with patch("deepmd.train.sampling.plan.rng.choice", side_effect=[0, 1, 0]):
            for _ in range(3):
                inputs, labels = eager.next_batch()
                shapes.append(inputs["atype"].shape)
                compare_training_step(compiled, eager, inputs, labels)
        assert shapes[0] == shapes[2]
        assert all(a != b for a, b in zip(shapes[0], shapes[1], strict=True))


def test_compiled_varying_nframes_with_params(water: dict) -> None:
    """Frame and atom feature widths must stay fixed when batch sizes equal them."""
    water["model"] = se_a_water_model()
    from tests.cases.sources.npy import (
        _generate_random_data_dir,
    )

    systems = ["eight", "four"]
    for system, natoms, seed in zip(systems, (8, 4), (42, 137), strict=True):
        _generate_random_data_dir(
            system,
            atom_types=[i % 2 for i in range(natoms)],
            nframes=4,
            seed=seed,
            nfparam=2,
            naparam=3,
        )
    water["model"]["fitting_net"].update(numb_fparam=2, numb_aparam=3)
    water["training"]["training_data"].update(systems=systems, batch_size=[2, 3])
    water["training"]["validation_data"]["systems"] = systems[:1]
    with paired_trainers(water) as (eager, compiled):
        with patch("deepmd.train.sampling.plan.rng.choice", side_effect=[0, 1, 0]):
            for nframes, natoms in [(2, 8), (3, 4), (2, 8)]:
                inputs, labels = eager.next_batch()
                assert inputs["atype"].shape == (nframes, natoms)
                assert inputs["fparam"].shape == (nframes, 2)
                assert inputs["aparam"].shape == (nframes, 3 * natoms)
                compare_training_step(
                    compiled, eager, inputs, labels, outputs=("energy", "force")
                )


def test_compile_warns_dpa1_with_attention(
    water: dict, caplog: pytest.LogCaptureFixture
) -> None:
    water["model"] = se_a_water_model()
    water["model"]["descriptor"] = {**_DESCRIPTOR_DPA1_NO_ATTN, "attn_layer": 2}
    water["training"]["enable_compile"] = True
    config, _ = resolve_training(water)
    with closing(Trainer(config)) as trainer:
        assert "attention layer" in caplog.text
        assert trainer.tasks["Default"].executor is not None
