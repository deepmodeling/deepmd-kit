# SPDX-License-Identifier: LGPL-3.0-or-later
import os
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

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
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
from tests.cases.sources.npy import (
    _generate_random_data_dir,
)
from tests.cases.training.multitask import (
    _make_multitask_config,
)
from tests.python.train.finetune.inputs import (
    finetune_config,
)
from tests.python.train.finetune.transfer import (
    CompositionTransfer,
)
from tests.python.train.finetune.transfer import (
    _training_directory as _training_directory,
)


class TestFinetuneComposition(CompositionTransfer):
    @staticmethod
    def _long_range_model() -> dict:
        return {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 4,
                "seed": 1,
            },
            "fitting_net": {"neuron": [16, 16], "seed": 1},
            "data_stat_nbatch": 1,
            "long_range": {
                "type": "latent_charge",
                "charge_net": {"neuron": [8], "seed": 1},
                "kernel": {"type": "les", "alpha": 1.0},
                "charge_constraint": {"source": "neutral"},
                "periodic": True,
                "k_grid_mode": "fixed",
            },
        }

    def test_shared_long_range_statistics(self) -> None:
        """Share learned readouts and keep each task's case and reciprocal grid."""
        from deepmd.dpmodel.neighbor.topology.reciprocal import (
            k_grid_bounds_of_cells,
        )

        target = self._long_range_model()
        target["long_range"]["kernel"]["alpha"] = 0.25
        data_dir = self.data_dir
        boxes = np.load(os.path.join(data_dir, "set.000", "box.npy"))
        config = _make_multitask_config(target["descriptor"], data_dir=data_dir)
        config["training"]["model_prob"] = {"model_1": 0.25, "model_2": 0.75}
        model = config["model"]
        model["shared_dict"]["readout"] = target["long_range"]
        for key, value in (("model_1", 2.0), ("model_2", 6.0)):
            task = model["model_dict"][key]
            task["long_range"] = "readout"
            task["fitting_net"].update(
                numb_fparam=1, default_fparam=[value], dim_case_embd=2
            )
        normalized, _ = resolve_training(deepcopy(config))

        # The first task adds a long-range module to an inherited local head.
        # A trained module from the second task must take priority over it.
        for mode, replace_kernel in (
            ("fixed", False),
            ("ragged", False),
            (None, False),
            ("fixed", True),
        ):
            with self.subTest(pretrained_grid=mode, replace_kernel=replace_kernel):
                params = deepcopy(normalized["model"]["model_dict"])
                if replace_kernel:
                    params["model_1"]["long_range"]["kernel"] = {"type": "sog"}
                else:
                    del params["model_1"]["long_range"]
                if mode is None:
                    del params["model_2"]["long_range"]
                else:
                    params["model_2"]["long_range"]["k_grid_mode"] = mode
                models = {key: build(deepcopy(p)) for key, p in params.items()}
                models["model_1"].set_case_embd(1)
                models["model_2"].set_case_embd(0)
                readout = models["model_2"].atomic_model.long_range
                if readout is not None:
                    readout.charge_net.fparam_avg.fill_(17.0)
                    if mode == "fixed":
                        readout.k_grid_bounds.fill_(23)
                    with torch.no_grad():
                        readout.kernel.log_alpha.zero_()
                        next(readout.charge_net.nets.parameters()).fill_(1.2)
                state = TaskModels(models, {"model_dict": params})

                def transfer() -> Trainer:
                    source = TrainingSource(
                        "", "finetune", state.model_params, state.state_dict()
                    )
                    return Trainer(*resolve_training(config, source))

                if replace_kernel:
                    # Replacing a kernel preserves the charge network. Two
                    # inherited networks must also agree on normalization.
                    charge = models["model_1"].atomic_model.long_range.charge_net
                    charge.nets.load_state_dict(readout.charge_net.nets.state_dict())
                    with self.assertRaisesRegex(ValueError, "charge_net.fparam_avg"):
                        transfer()
                    charge.fparam_avg.copy_(readout.charge_net.fparam_avg)
                trainer = transfer()
                self.addCleanup(trainer.close)
                left, right = (
                    task.model.atomic_model.long_range
                    for task in trainer.tasks.values()
                )
                for name, parameter in left.named_parameters():
                    self.assertIs(right.get_parameter(name), parameter)
                self.assertIs(left.charge_net.fparam_avg, right.charge_net.fparam_avg)
                left.eval()
                self.assertTrue(right.kernel.training)
                self.assertIsNot(left.k_grid_bounds, right.k_grid_bounds)
                avg = left.charge_net.fparam_avg
                expected = 17.0 if readout is not None else 5.0
                torch.testing.assert_close(avg, avg.new_tensor([expected]))
                cutoff = left.kernel.kspace_cutoff(left.kspace_tolerance)
                bounds = k_grid_bounds_of_cells(boxes, cutoff).max(axis=0)
                torch.testing.assert_close(
                    left.k_grid_bounds, left.k_grid_bounds.new_tensor(bounds)
                )
                torch.testing.assert_close(
                    right.k_grid_bounds,
                    readout.k_grid_bounds if mode == "fixed" else left.k_grid_bounds,
                )
                for key, task in trainer.tasks.items():
                    torch.testing.assert_close(
                        task.model.atomic_model.long_range.charge_net.case_embd,
                        models[key].get_fitting_net().case_embd,
                    )
                if readout is not None:
                    torch.testing.assert_close(
                        left.kernel.log_alpha, readout.kernel.log_alpha
                    )
                    torch.testing.assert_close(
                        left.charge_net.nets.state_dict(),
                        readout.charge_net.nets.state_dict(),
                    )

    @pytest.mark.usefixtures("deterministic_reductions")
    def test_new_parent_element_defers_grid_until_kernel_transfer(self) -> None:
        """Recover the full reciprocal sum when the transferred cutoff is larger."""
        from deepmd.dpmodel.neighbor.topology.reciprocal import (
            k_grid_bounds_of_cells,
        )

        _generate_random_data_dir("data", [0, 1, 1, 0, 1, 1, 0, 2], nframes=2, seed=1)
        child = self._long_range_model()
        child["type_map"] = ["O", "H", "C"]
        child["long_range"]["k_grid_mode"] = "ragged"
        params = {
            "type": "linear_ener",
            "type_map": ["O", "H"],
            "weights": "sum",
            "models": [child],
        }
        state = TaskModels(build(deepcopy(params)), params)
        source = TrainingSource("", "finetune", params, state.state_dict())
        target = deepcopy(params)
        target["type_map"] = child["type_map"]
        interaction = target["models"][0]["long_range"]
        interaction["kernel"]["alpha"] = 0.25
        sample = Path("data/set.000")
        coords = torch.as_tensor(np.load(sample / "coord.npy"), device=default_device())
        types = torch.as_tensor(
            np.loadtxt("data/type.raw", dtype=int), device=default_device()
        )
        box = torch.as_tensor(np.load(sample / "box.npy"), device=default_device())
        results = []
        for mode in ("ragged", "fixed"):
            interaction["k_grid_mode"] = mode
            config = finetune_config("data", target)
            with closing(Trainer(*resolve_training(config, source))) as trainer:
                model = trainer.tasks["Default"].model.eval()
                if mode == "fixed":
                    readout = model.atomic_model.models[0].long_range
                    cutoff = readout.kernel.kspace_cutoff(readout.kspace_tolerance)
                    expected = k_grid_bounds_of_cells(box.cpu().numpy(), cutoff)
                    np.testing.assert_array_equal(
                        readout.k_grid_bounds.cpu().numpy(), expected.max(axis=0)
                    )
                results.append(
                    forward_graph(
                        model, coords.reshape(2, -1, 3), types.expand(2, -1), box
                    )
                )
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(results[0][key], results[1][key])

    def test_finetune_short_range_into_long_range(self) -> None:
        """A checkpoint without a long-range module fine-tunes into one with it.

        The descriptor and the fitting net come from the checkpoint, while the
        new periodic module starts from its initialization and takes the
        input statistics of the fine-tuning data, here the bounds of its fixed
        k grid, before the bias adjustment evaluates the complete model.
        """
        target = self._long_range_model()
        plain = deepcopy(target)
        del plain["long_range"]
        trainer = self._transfer(plain, target)
        long_range = trainer.tasks["Default"].model.atomic_model.long_range
        self.assertTrue(torch.all(long_range.k_grid_bounds > 0))
        trainer.run()

    def test_finetune_replaces_kernel_without_recalibrating_charges(self) -> None:
        """A kernel change sizes its own grid while retaining the charge mapping."""
        from deepmd.dpmodel.neighbor.topology.reciprocal import (
            k_grid_bounds_of_cells,
        )

        params = self._long_range_model()
        params["fitting_net"].update(
            dim_case_embd=2, numb_fparam=1, default_fparam=[5.0]
        )
        model = build(deepcopy(params))
        model.set_case_embd(1)
        original = model.atomic_model.long_range
        original.charge_net.set_case_embd(0)
        original.charge_net.fparam_avg.fill_(17.0)
        with torch.no_grad():
            next(original.charge_net.nets.parameters()).add_(0.25)
        original.k_grid_bounds.fill_(23)
        source = TrainingSource(
            "", "finetune", params, TaskModels(model, params).state_dict()
        )
        target = deepcopy(params)
        target["long_range"]["kernel"] = {"type": "sog", "n_gaussian": 3}
        config = finetune_config(self.data_dir, target)
        with pytest.raises(ValueError, match=r"long_range\.kernel\.type.*sog.*les"):
            resolve_training(config, source, use_pretrain_script=True)
        with closing(Trainer(*resolve_training(config, source))) as trainer:
            readout = trainer.tasks["Default"].model.atomic_model.long_range
            torch.testing.assert_close(
                readout.charge_net.state_dict(), original.charge_net.state_dict()
            )
            cells = np.load(os.path.join(self.data_dir, "set.000", "box.npy"))
            cutoff = readout.kernel.kspace_cutoff(readout.kspace_tolerance)
            bounds = k_grid_bounds_of_cells(cells, cutoff).max(axis=0)
            np.testing.assert_array_equal(readout.k_grid_bounds.cpu().numpy(), bounds)

    def test_finetune_shared_charge_inputs(self) -> None:
        """Shared charges retain the target conditions and distinct task inputs."""
        params = self._long_range_model()
        params["long_range"]["kernel"]["alpha"] = 0.25
        params["long_range"]["k_grid_bounds"] = [8, 9, 10]
        params["fitting_net"].update(
            dim_case_embd=2, numb_fparam=1, default_fparam=[5.0]
        )
        model = build(deepcopy(params))
        source = TrainingSource(
            "", "finetune", params, TaskModels(model, params).state_dict()
        )
        config = _make_multitask_config(params["descriptor"])
        config["model"]["shared_dict"]["charges"] = {
            **params["long_range"],
            "k_grid_bounds": [11, 12, 13],
        }
        for name, head, value in (
            ("model_1", "Default", 1.0),
            ("model_2", "RANDOM", 2.0),
        ):
            task = config["model"]["model_dict"][name]
            task["long_range"] = "charges"
            task["finetune_head"] = head
            task["fitting_net"] = {**params["fitting_net"], "default_fparam": [value]}
        with closing(Trainer(*resolve_training(config, source))) as trainer:
            left, right = (task.model.atomic_model for task in trainer.tasks.values())
            self.assertIs(
                left.long_range.kernel.log_alpha, right.long_range.kernel.log_alpha
            )
            for atom, value in ((left, 1.0), (right, 2.0)):
                self.assertEqual(atom.long_range.k_grid_bounds.tolist(), [11, 12, 13])
                for net in (atom.fitting_net, atom.long_range.charge_net):
                    self.assertEqual(net.default_fparam_tensor.tolist(), [value])
            # The inherited charge network already uses the zero code.
            self.assertEqual(left.long_range.charge_net.case_embd.tolist(), [0, 0])
            self.assertEqual(right.long_range.charge_net.case_embd.tolist(), [1, 0])
