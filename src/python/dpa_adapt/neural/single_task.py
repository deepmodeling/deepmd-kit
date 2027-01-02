# SPDX-License-Identifier: LGPL-3.0-or-later
"""Train a property head from scratch or adapt a selected descriptor."""

from __future__ import (
    annotations,
)

import copy
import os
from typing import (
    TYPE_CHECKING,
)

from deepmd.train.prepare.transfer import (
    project_backbone,
    select_source,
)
from dpa_adapt.data.labels import (
    validate_fparam_dim,
    validate_property,
)
from dpa_adapt.descriptors.extraction import (
    resolve_pretrained,
)
from dpa_adapt.neural.training import (
    TrainingSchedule,
    prepare_data_split,
    property_fitting_net,
    property_loss,
    train_model,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from torch.distributed import (
        ProcessGroup,
    )

    from dpa_adapt.neural.result import (
        NeuralModel,
    )


DPA3_DESCRIPTOR_DEFAULT = {
    "type": "dpa3",
    "repflow": {
        "n_dim": 128,
        "e_dim": 64,
        "a_dim": 32,
        "nlayers": 16,
        "e_rcut": 6.0,
        "e_rcut_smth": 5.3,
        "e_sel": 1200,
        "a_rcut": 4.0,
        "a_rcut_smth": 3.5,
        "a_sel": 300,
        "axis_neuron": 4,
        "a_compress_rate": 1,
        "a_compress_e_rate": 2,
        "a_compress_use_split": True,
        "update_angle": True,
        "smooth_edge_update": True,
        "use_dynamic_sel": True,
        "sel_reduce_factor": 10.0,
        "update_style": "res_residual",
        "update_residual": 0.1,
        "update_residual_init": "const",
        "n_multi_edge_message": 1,
        "optim_update": True,
        "use_exp_switch": True,
        "fix_stat_std": 0.3,
    },
    "activation_function": "silut:3.0",
    "precision": "float32",
    "use_tebd_bias": False,
    "concat_output_tebd": False,
    "exclude_types": [],
    "env_protection": 0.0,
    "trainable": True,
    "use_econf_tebd": False,
}

_VALID_LOSSES = ("mse", "smooth_mae")


class DPATrainer(TrainingSchedule):
    """
    Train a downstream property head with a frozen or trainable descriptor.

    Parameters
    ----------
    pretrained : str or None
        Path to a DPA pretrained checkpoint (.pt). ``None`` trains from scratch.
    init_branch : str
        Branch name in the checkpoint used to initialize the descriptor.
        Only consulted when ``pretrained`` is given.
    freeze_backbone : bool
        Freeze the descriptor when True. Requires ``pretrained``.
    property_name : str, optional
        Property file stem under each ``set.*/`` directory. Training defaults
        to ``"homo"``.
    task_dim : int, optional
        Number of property components. Training defaults to one.
    intensive : bool, optional
        Average atomic contributions within a frame when True, otherwise sum them.
        Training defaults to True.
    train_systems, valid_systems : str or list[str]
        Globs (or list of globs) resolving to deepmd/npy system directories.
        Both are required by ``fit()``.
    type_map : list[str], optional
        Element symbols, inferred from the selected pretrained task when omitted.
        Required when training from scratch.
    fitting_net_params : dict, optional
        Override the default property head settings, including the label and width.
    fparam_dim : int, optional
        Number of conditioning values in each row of fparam.npy.
        Training defaults to zero.
    learning_rate, stop_lr : float
        Exp-decay LR endpoints.
    decay_steps : int
        Steps between LR decays (DeePMD-kit ``exp`` scheduler).  Default 1000.
    warmup_steps : int
        Linear LR warmup steps (DeePMD-kit native).  0 = disabled.
    max_steps : int, optional
        Total training steps, default 100000.
    batch_size : str or int
        DeePMD-kit batch_size spec (e.g. ``"auto:512"``).
    loss_function : str
        ``"mse"`` or ``"smooth_mae"``.
    seed : int
        Random seed.
    output_dir : str
        Directory for checkpoints, input.json, and manifests.
    save_freq, disp_freq : int
        DeePMD-kit save/display intervals.
    """

    def __init__(
        self,
        pretrained: str | Path | None = None,
        init_branch: str | None = None,
        freeze_backbone: bool = False,
        property_name: str = "homo",
        task_dim: int = 1,
        intensive: bool = True,
        train_systems: str | list | None = None,
        valid_systems: str | list | None = None,
        type_map: list | None = None,
        fitting_net_params: dict | None = None,
        fparam_dim: int = 0,
        learning_rate: float = 1e-3,
        stop_lr: float = 1e-5,
        decay_steps: int | None = 1000,
        warmup_steps: int = 0,
        max_steps: int = 100_000,
        batch_size: str | int = "auto:512",
        loss_function: str = "mse",
        seed: int = 42,
        output_dir: str = "./dpa_output",
        save_freq: int = 10_000,
        disp_freq: int = 1_000,
    ) -> None:
        if type_map is not None and (
            not isinstance(type_map, list)
            or not all(isinstance(name, str) for name in type_map)
        ):
            raise ValueError("type_map must be a list of element symbol strings.")
        self.property_name = property_name
        self.task_dim = task_dim
        validate_property(property_name, task_dim)
        if loss_function not in _VALID_LOSSES:
            raise ValueError(
                f"loss_function must be one of {_VALID_LOSSES}; got {loss_function!r}."
            )
        validate_fparam_dim(fparam_dim)

        super().__init__(
            learning_rate=learning_rate,
            stop_lr=stop_lr,
            decay_steps=decay_steps,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            seed=seed,
            output_dir=output_dir,
            save_freq=save_freq,
            disp_freq=disp_freq,
        )
        self.pretrained = pretrained
        self.init_branch = init_branch
        self.freeze_backbone = freeze_backbone
        self.intensive = intensive
        self.train_systems = train_systems
        self.valid_systems = valid_systems
        self.type_map = type_map
        self.fitting_net_params = fitting_net_params
        self.fparam_dim = fparam_dim
        self.batch_size = batch_size
        self.loss_function = loss_function

    def _build_config(
        self, params: dict | None = None
    ) -> tuple[dict, dict[str, list[str]]]:
        config = self.training_options(property_task=True)
        fitting = property_fitting_net(
            self.property_name,
            self.task_dim,
            intensive=self.intensive,
            seed=self.seed,
            fparam_dim=self.fparam_dim,
            overrides=self.fitting_net_params,
        )
        type_map = self.type_map or (list(params["type_map"]) if params else None)
        selected = {}
        for group, systems in (
            ("training_data", self.train_systems),
            ("validation_data", self.valid_systems),
        ):
            config["training"][group], selected[group] = prepare_data_split(
                systems,
                group,
                batch_size=self.batch_size,
                fparam_dim=fitting.get("numb_fparam", 0),
            )
        if params is None:
            model = {"descriptor": copy.deepcopy(DPA3_DESCRIPTOR_DEFAULT)}
            model["descriptor"]["seed"] = self.seed
        else:
            model, _ = project_backbone(
                params,
                type_map,
                trainable=not self.freeze_backbone,
                seed=self.seed,
            )
            model["finetune_head"] = "RANDOM"
        model["type_map"] = type_map
        model["fitting_net"] = fitting
        config["model"] = model
        config["loss"] = property_loss(self.loss_function)
        return config, selected

    def fit(self, *, process_group: ProcessGroup | None = None) -> NeuralModel:
        """Train and return the published downstream property model."""
        if self.train_systems is None or self.valid_systems is None:
            raise ValueError(
                "Both train_systems and valid_systems are required for fit()."
            )
        if self.freeze_backbone and self.pretrained is None:
            raise ValueError(
                "Freezing the descriptor requires a pretrained checkpoint. "
                "Provide pretrained or set freeze_backbone=False."
            )
        if self.type_map is None and self.pretrained is None:
            raise ValueError("type_map is required when training from scratch.")
        source = params = branch = None
        if self.pretrained is not None:
            path = resolve_pretrained(self.pretrained)
            if not os.path.isfile(path):
                raise ValueError(f"pretrained checkpoint not found: {path!r}.")
            source, params, branch = select_source(path, self.init_branch)
        config, _ = self._build_config(params)
        return train_model(
            config,
            source,
            source_task=branch,
            preserve_descriptor_task=self.freeze_backbone,
            process_group=process_group,
        )
