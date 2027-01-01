# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import shutil
from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.checkpoint.definition import (
    restore_definition,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.definition.bridging import (
    expand_bridging_method,
)
from deepmd.dpmodel.elements.prior import (
    element_prior,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.finetune import (
    finetune_definition,
    transfer_finetune_weights,
)
from deepmd.train.prepare.inheritance import (
    get_finetune_rules,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.compositions.bridging import (
    ZBL_CONFIG,
)
from tests.cases.data.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.dpa4c import _config as dpa4c_model_config
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.training.multitask import (
    _make_multitask_config,
)
from tests.python.train.finetune.transfer import (
    CompositionTransfer,
    EnergyTransfer,
)
from tests.python.train.finetune.transfer import (
    _training_directory as _training_directory,
)


class TestEnergyModelDPA1(EnergyTransfer):
    def test_init_model_without_pair_table_file(self) -> None:
        """Direct initialization reconstructs archived pair tables without the source file."""
        table = "water.table"
        shutil.copyfile(SYNTHETIC_THREE_TYPE_TABLE, table)
        config = deepcopy(self.config)
        config["model"].update(
            type_map=["O", "H", "B"],
            use_srtab="water.table",
            smin_alpha=0.1,
            sw_rmin=0.2,
            sw_rmax=1.0,
        )
        config["model"]["descriptor"]["attn_layer"] = 0
        resolved, _ = resolve_training(deepcopy(config))
        model = build(deepcopy(resolved["model"]))
        checkpoint = "water.pt"
        torch.save(
            {"model": TaskModels(model, resolved["model"]).state_dict()}, checkpoint
        )
        os.remove(table)

        for use_pretrain_script in (True, False):
            with self.subTest(use_pretrain_script=use_pretrain_script):
                source = TrainingSource.load(init_model=checkpoint)
                trainer = Trainer(
                    *resolve_training(
                        deepcopy(config),
                        source,
                        use_pretrain_script=use_pretrain_script,
                    ),
                    compute_neighbor_stats=False,
                )
                self.addCleanup(trainer.close)
                self.assertEqual(trainer.start_step, 0)
                restored = trainer.tasks["Default"].model.atomic_model.models[1]
                expected = model.atomic_model.models[1]
                torch.testing.assert_close(
                    restored.tab_info.cpu(), expected.tab_info.cpu(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    restored.tab_data.cpu(), expected.tab_data.cpu(), rtol=0, atol=0
                )
                result = trainer.train_step(trainer.tasks["Default"], 0)
                self.assertTrue(result.step_applied)


def test_explicit_bridge_case_codes() -> None:
    """Each independent fitting owns its width and first code after a bridge."""
    config = _make_multitask_config(se_a_water_model()["descriptor"])
    branch = deepcopy(ZBL_CONFIG)
    branch["type_map"] = ["O", "H"]
    branch["fitting_net"]["dim_case_embd"] = 2
    explicit = expand_bridging_method(deepcopy(branch))
    explicit["models"].reverse()
    branch["fitting_net"]["dim_case_embd"] = 3
    config["model"] = {"model_dict": {"model_1": explicit, "model_2": branch}}
    with closing(Trainer(*resolve_training(deepcopy(config)))) as trainer:
        codes = [
            task.model.get_fitting_net().case_embd.tolist()
            for task in trainer.tasks.values()
        ]
        assert codes == [[1.0, 0.0], [1.0, 0.0, 0.0]]


@pytest.mark.parametrize("family", ["dpa4", "dpa4c"])
def test_compound_transfer_retains_child_element_rows(family: str) -> None:
    """A child can retain an element omitted by the parent and use its own order."""
    params = dpa4_model_config() if family == "dpa4" else dpa4c_model_config()
    params["type_map"] = ["Fe", "C", "U"]
    state = {}
    if family == "dpa4":
        params["descriptor"]["use_element_prior"] = True
    else:
        table = element_prior(params["type_map"], padding=True)[0]
        table[:-1] += 0.5
        state["atomic_model.descriptor.pair_film.periodic_prior"] = torch.as_tensor(
            table
        )
    model = build(restore_definition(params, state, prefix="")).to(default_device())
    prior = (
        "type_embedding.element_prior.prior_features"
        if family == "dpa4"
        else "pair_film.periodic_prior"
    )
    values = model.get_descriptor().get_buffer(prior)
    values[:-1].add_(0.25)
    coords = values.new_tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
    types = torch.tensor([[0, 1, 1]], device=default_device())
    reference = forward_graph(model.eval(), coords.clone().requires_grad_(), types)
    composed = {
        "type": "linear_ener",
        "type_map": ["C", "Fe"],
        "weights": "sum",
        "models": [{"type_map": ["U", "Fe", "C"], "descriptor": {}}],
    }
    for target, rows, indices in (
        (composed, [2, 0, 1], 1 - types),
        ({"type_map": ["Fe", "C"]}, [0, 1], types),
    ):
        source = TrainingSource(
            "", "finetune", params, TaskModels(model, params).state_dict()
        )
        params, rules = get_finetune_rules(source, target, change_model_params=True)
        rule = rules["Default"]
        model = build(finetune_definition(source, params, rule)).to(default_device())
        transfer_finetune_weights(source, model, params, rule)
        if family == "dpa4c":
            rows.append(3)
        actual = model.get_descriptor().get_buffer(prior)
        torch.testing.assert_close(actual, values[rows], rtol=0, atol=0)
        prediction = forward_graph(
            model.eval(), coords.clone().requires_grad_(), indices
        )
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(prediction[key], reference[key])


class TestFinetuneComposition(CompositionTransfer):
    def test_finetune_permuted_child(self) -> None:
        """Keep the parent's bias order and the learned child's local type order."""
        plain = deepcopy(DPA2_CONFIG)
        plain["descriptor"]["seed"] = 1
        plain["descriptor"]["repinit"]["set_davg_zero"] = False
        composed = {
            "type": "linear_ener",
            "type_map": ["O", "H"],
            "models": [{**plain, "type_map": ["H", "O"]}],
        }
        model = build(plain).to(default_device()).eval()
        model.atomic_model.descriptor.repinit.mean[1, :, 0] = 0.75
        bias = model.atomic_model.out_bias
        bias[0, :, 0] = bias.new_tensor([3.0, 5.0])
        coords = bias.new_tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
        types = torch.tensor([[0, 1, 1]], device=default_device())
        reference = forward_graph(model, coords.clone().requires_grad_(), types)

        # Cross both model boundaries and change a child's order in place.
        params = plain
        for target in (composed, {**composed, "models": [plain]}, plain):
            source = TrainingSource(
                path="",
                mode="finetune",
                model_params=params,
                model_state=TaskModels(model, model_params=params).state_dict(),
            )
            params, rules = get_finetune_rules(
                source, target, change_model_params=False
            )
            model = build(params).to(default_device()).eval()
            transfer_finetune_weights(source, model, params, rules["Default"])
            torch.testing.assert_close(model.atomic_model.out_bias, bias)
            result = forward_graph(model, coords.clone().requires_grad_(), types)
            for key in ("energy", "force", "virial"):
                torch.testing.assert_close(result[key], reference[key])

    def test_finetune_pair_table_order(self) -> None:
        """The same replacement O-O table gives the same force in either order."""
        distance = np.linspace(0.0, 3.0, 13)
        energy = (distance - 3.0) ** 2
        values = np.column_stack((distance, energy, distance - 3.0, 2 * energy))

        def composition(names: list[str], columns: np.ndarray) -> dict:
            path = Path("-".join(names))
            np.savetxt(path, columns)
            table = {
                "type": "pairtab",
                "tab_file": str(path),
                "type_map": names,
                "rcut": 3.0,
                "sel": 6,
            }
            return {
                "type": "linear_ener",
                "type_map": ["O", "H"],
                "models": [deepcopy(DPA2_CONFIG), table],
            }

        params = composition(["O", "H"], values)
        original = build(params).to(default_device()).eval()
        source = TrainingSource(
            "", "finetune", params, TaskModels(original, params).state_dict()
        )
        coord = original.get_out_bias().new_tensor([[[0, 0, 0], [1, 0, 0]]])
        types = torch.zeros((1, 2), dtype=torch.long, device=default_device())
        prior = forward_graph(original, coord, types)

        def transfer(target: dict) -> dict[str, torch.Tensor]:
            params, rules = get_finetune_rules(
                source, target, change_model_params=False
            )
            tuned = build(params).to(default_device()).eval()
            transfer_finetune_weights(source, tuned, params, rules["Default"])
            return forward_graph(tuned, coord, types)

        # Only the O-O column changes. Each of the two terms has weight 1/2.
        values[:, 1] *= 3
        result = transfer(composition(["O", "H"], values))
        swapped = transfer(composition(["H", "O"], values[:, [0, 3, 2, 1]]))
        # Only the target table needs to cover the added species. Parent,
        # learned term and fixed table each use a different element order.
        extended = composition(["H", "B", "O"], values[:, [0, 3, 2, 2, 3, 2, 1]])
        extended["type_map"] = ["O", "H", "B"]
        extended["models"][0]["type_map"] = ["B", "H", "O"]
        expanded = transfer(extended)
        self.assertGreater((result["force"] - prior["force"]).abs().max().item(), 1.0)
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(result[key], swapped[key])
            torch.testing.assert_close(result[key], expanded[key])

    def test_finetune_reordered_bridge(self) -> None:
        """A learned child's exclusion applies to its own bias after reordering."""
        params = expand_bridging_method(deepcopy(ZBL_CONFIG))
        params["models"][0].update(pair_exclude_types=[[0, 1]], atom_exclude_types=[1])
        original = build(params).to(default_device()).eval()
        self.assertIsNone(original.atomic_model.fused_decomposition())
        learned, analytical = original.atomic_model.models
        learned.out_bias.fill_(2.0)
        analytical.out_bias.fill_(1.0)
        source = TrainingSource(
            "", "finetune", params, TaskModels(original, params).state_dict()
        )
        target = deepcopy(params)
        target["models"].reverse()
        target["models"][1]["fitting_net"]["seed"] = 20
        target, rules = get_finetune_rules(source, target, change_model_params=False)
        model = build(target).to(default_device()).eval()
        transfer_finetune_weights(source, model, target, rules["Default"])

        coords = learned.out_bias.new_tensor([[[0, 0, 0], [0, 3.5, 0], [1.2, 0, 0]]])
        types = torch.tensor([[0, 1, 0]], device=default_device())
        expected = forward_graph(original, coords, types)
        self.assertEqual(expected["atom_energy"][0, 1, 0].item(), 1.0)
        self.assertGreater(expected["force"].abs().max().item(), 1e-8)
        actual = forward_graph(model, coords, types)
        for key in ("atom_energy", "energy", "force", "virial"):
            torch.testing.assert_close(actual[key], expected[key])

    def _finetune_across_bridging(
        self,
        source_bridged: bool,
        source_task: str | None = None,
    ) -> None:
        """Transfer the learned networks and preserve the target contact policy."""
        plain = {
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
            "data_stat_nbatch": 1,
        }
        bridged = {**deepcopy(plain), "bridging_method": "zbl"}
        source, target = (bridged, plain) if source_bridged else (plain, bridged)
        tuned = self._transfer(source, target, source_task)
        ft_state = tuned.wrapper.state_dict()
        if source_task == "RANDOM":
            self.assertFalse(
                bool(ft_state["model.Default.atomic_model.out_bias"].any())
            )
        edges = [key for key in ft_state if key.endswith(".contact_clamp.edges")]
        records = [key for key in ft_state if key.endswith(".contact_clamp.contacts")]
        # Only a bridged target has a clamp, and a plain source recorded
        # no edges for it to inherit.
        self.assertEqual(len(edges), 0 if source_bridged else 1)
        for key in edges:
            torch.testing.assert_close(
                ft_state[key],
                torch.as_tensor(
                    ContactClamp.initial_edges(["O", "H"]),
                    dtype=ft_state[key].dtype,
                    device=ft_state[key].device,
                ),
                msg=f"{key} should start from the covalent bond lengths",
            )
        self.assertEqual(len(records), len(edges))
        for key in records:
            self.assertTrue(torch.isinf(ft_state[key]).all(), key)

    def test_finetune_plain_into_bridged(self) -> None:
        """A plain DPA4C checkpoint fine-tunes into its ZBL-bridged composition."""
        self._finetune_across_bridging(source_bridged=False)

    def test_finetune_bridged_into_plain(self) -> None:
        """A ZBL-bridged DPA4C checkpoint fine-tunes into the plain model."""
        self._finetune_across_bridging(source_bridged=True)

    def test_finetune_random_fitting_into_bridged(self) -> None:
        """A RANDOM fitting of a bridged target takes the plain descriptor."""
        self._finetune_across_bridging(source_bridged=False, source_task="RANDOM")

    def test_frozen_descriptor_contact_clamp_policy(self) -> None:
        """Restart preserves the recorded policy of branch-local contact clamps."""
        descriptor = {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "trainable": False,
            "seed": 1,
        }
        config = _make_multitask_config(
            descriptor, data_dir=self.data_dir, numb_steps=2
        )
        config["training"].update(seed=7, save_freq=1)
        for task in config["training"]["data_dict"].values():
            task["training_data"]["batch_size"] = 3
        for branch in config["model"]["model_dict"].values():
            branch["bridging_method"] = "zbl"

        def raise_clamp(model: torch.nn.Module) -> torch.nn.Module:
            clamp = model.get_descriptor().contact_clamp
            with torch.no_grad():
                clamp.start[:2, :2] = 10.0
                clamp.edges[:2, :2] = 10.0
            return clamp

        # Fresh training with a frozen descriptor freezes branch-local contacts.
        initial = Trainer(*resolve_training(deepcopy(config)))
        self.addCleanup(initial.close)
        desc_before = {
            name: param.detach().clone()
            for name, param in initial.tasks["model_1"]
            .model.get_descriptor()
            .named_parameters()
        }
        clamps = [raise_clamp(task.model) for task in initial.tasks.values()]
        self.assertIsNot(clamps[0], clamps[1])
        self.assertTrue(all(clamp.frozen for clamp in clamps))
        self.assertTrue(initial.wrapper.train_infos["freeze_descriptor_contacts"])
        for step, key in enumerate(("model_1", "model_2")):
            self.assertTrue(initial.train_step(initial.tasks[key], step).step_applied)
        for clamp in clamps:
            self.assertTrue(torch.isinf(clamp.contacts).all())
            torch.testing.assert_close(
                clamp.edges[:2, :2],
                torch.full(
                    (2, 2), 10.0, dtype=clamp.edges.dtype, device=clamp.edges.device
                ),
            )
        for name, before in desc_before.items():
            param = initial.tasks["model_1"].model.get_descriptor().get_parameter(name)
            self.assertFalse(param.requires_grad)
            torch.testing.assert_close(param, before, rtol=0, atol=0)
        initial.save_checkpoint(2)

        # Restart with the recorded freeze policy keeps contacts frozen.
        recorded = Trainer(
            *resolve_training(
                deepcopy(config), TrainingSource.load(restart_model="model.ckpt-2.pt")
            )
        )
        self.addCleanup(recorded.close)
        for task in recorded.tasks.values():
            clamp = raise_clamp(task.model)
            self.assertTrue(clamp.frozen)
            self.assertTrue(recorded.train_step(task, 2).step_applied)
            self.assertTrue(torch.isinf(clamp.contacts).all())

        saved = torch.load("model.ckpt-2.pt", map_location="cpu", weights_only=True)
        info = saved["model"]["_extra_state"]["train_infos"]
        info.pop("freeze_descriptor_contacts")
        torch.save(saved, "missing_policy.pt")
        source = TrainingSource.load(restart_model="missing_policy.pt")
        with self.assertRaisesRegex(ValueError, "freeze_descriptor_contacts"):
            Trainer(*resolve_training(deepcopy(config), source))

        # An explicit observation policy remains independent of parameter updates.
        info["freeze_descriptor_contacts"] = False
        torch.save(saved, "legacy_contacts.pt")
        legacy = Trainer(
            *resolve_training(
                deepcopy(config),
                TrainingSource.load(restart_model="legacy_contacts.pt"),
            )
        )
        self.addCleanup(legacy.close)
        self.assertFalse(legacy.wrapper.train_infos["freeze_descriptor_contacts"])
        for task in legacy.tasks.values():
            clamp = raise_clamp(task.model)
            self.assertFalse(clamp.frozen)
            self.assertTrue(legacy.train_step(task, 2).step_applied)
            self.assertTrue(torch.isfinite(clamp.contacts[0, 1]).all())
            self.assertLess(clamp.edges[0, 1].item(), 10.0)
        for name, before in desc_before.items():
            param = legacy.tasks["model_1"].model.get_descriptor().get_parameter(name)
            self.assertFalse(param.requires_grad)
            torch.testing.assert_close(param, before, rtol=0, atol=0)
