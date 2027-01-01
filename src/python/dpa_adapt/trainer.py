# SPDX-License-Identifier: LGPL-3.0-or-later
"""Train a property head from scratch or adapt a selected descriptor."""

from __future__ import (
    annotations,
)

import copy
import hashlib
import json
import logging
import os
from typing import (
    TYPE_CHECKING,
)

from deepmd.config.model import (
    FITTING_FIELD_ALIASES,
    canonical_fields,
)
from dpa_adapt._validation import (
    validate_fparam_dim,
    validate_property,
)
from dpa_adapt.evaluation import (
    NeuralTask,
)
from dpa_adapt.training import (
    TrainingSchedule,
    adaptation_inputs,
    checkpoint_digest,
    checkpoint_store,
    completed_model,
    load_pretrained,
    prepare_data_split,
    property_fitting_net,
    property_loss,
    resolve_pretrained,
    train_model,
    training_checkpoint,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

_LOG = logging.getLogger("dpa_adapt.trainer")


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


def _check_checkpoint(
    path: Path, filename_step: int, expected_step: int, config: dict
) -> None:
    """Confirm that a numbered checkpoint belongs to the requested property run."""
    expected = config["model"]
    model = completed_model(path, filename_step, expected["fitting_net"])
    info = model.get("info") or {}
    recorded = info.get("adaptation_source")
    if recorded != expected.get("info", {}).get("adaptation_source"):
        raise ValueError(
            f"Checkpoint {path} does not identify the requested pretrained "
            "model and task. Choose a fresh output_dir."
        )
    if filename_step != expected_step or model.get("type_map") != expected["type_map"]:
        raise ValueError(
            f"Checkpoint {path} does not match step {expected_step}, the requested "
            "property head or the element order. Choose a fresh output_dir."
        )
    if info.get("adaptation_run") != expected["info"]["adaptation_run"]:
        raise ValueError(
            f"Checkpoint {path} does not identify the same model, data, loss and "
            "learning schedule. Choose a fresh output_dir."
        )


def _canonical_system(path: str) -> str:
    """Resolve filesystem links while preserving an HDF5 group suffix."""
    container, sep, group = path.partition("#")
    if sep and os.path.isfile(container):
        return f"{os.path.realpath(container)}#{group}"
    return os.path.realpath(path)


def _run_identity(config: dict, systems: dict[str, list[str]]) -> str:
    """Bind checkpoint reuse to the training inputs and total step plan."""
    training = {
        key: value
        for key, value in config["training"].items()
        if key not in {"disp_freq", "save_freq", "disp_file", "save_ckpt"}
    }
    for group in ("training_data", "validation_data"):
        training[group] = {
            **training[group],
            "systems": [_canonical_system(path) for path in systems[group]],
        }
    request = {**config, "training": training}
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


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
        to ``"homo"``. Evaluation before fitting uses the checkpoint's label.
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
        Total training steps, default 100000. Evaluation before fitting opens
        the requested step, or the latest numbered checkpoint when omitted.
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
        property_name: str | None = None,
        task_dim: int | None = None,
        intensive: bool | None = None,
        train_systems: str | list | None = None,
        valid_systems: str | list | None = None,
        type_map: list | None = None,
        fitting_net_params: dict | None = None,
        fparam_dim: int | None = None,
        learning_rate: float = 1e-3,
        stop_lr: float = 1e-5,
        decay_steps: int | None = 1000,
        warmup_steps: int = 0,
        max_steps: int | None = None,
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
        validate_property(*self._training_target())
        if loss_function not in _VALID_LOSSES:
            raise ValueError(
                f"loss_function must be one of {_VALID_LOSSES}; got {loss_function!r}."
            )
        if fparam_dim is not None:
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
        self._trained_task: NeuralTask | None = None

    @property
    def mode(self) -> str:
        """Return LP for a frozen descriptor or FT for a trainable one, including scratch."""
        return "LP" if self.freeze_backbone else "FT"

    def _training_target(self) -> tuple[str, int]:
        return (
            "homo" if self.property_name is None else self.property_name,
            1 if self.task_dim is None else self.task_dim,
        )

    def _build_config(
        self, params: dict | None = None
    ) -> tuple[dict, dict[str, list[str]]]:
        config = self.training_options(property_task=True)
        fitting = property_fitting_net(
            *self._training_target(),
            intensive=True if self.intensive is None else self.intensive,
            seed=self.seed,
            fparam_dim=self.fparam_dim or 0,
            overrides=self.fitting_net_params,
        )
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
            model, _ = adaptation_inputs(
                params,
                self.type_map,
                trainable=not self.freeze_backbone,
                seed=self.seed,
            )
            model["finetune_head"] = "RANDOM"
        model["type_map"] = self.type_map
        model["fitting_net"] = fitting
        config["model"] = model
        config["loss"] = property_loss(self.loss_function)
        return config, selected

    def fit(self) -> str:
        """
        Train a downstream property model.

        Returns
        -------
        str
            Path to the final ``model.ckpt-<step>.pt``.

        Notes
        -----
        Training reuses a matching checkpoint at ``max_steps``.
        A higher step limit starts a fresh run from the initial model.
        Use a separate directory when changing the experiment.
        """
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
        source = params = head = None
        if self.pretrained is not None:
            path = resolve_pretrained(self.pretrained)
            if not os.path.isfile(path):
                raise ValueError(f"pretrained checkpoint not found: {path!r}.")
            source, params, head = load_pretrained(path, self.init_branch)
            if self.type_map is None:
                self.type_map = list(params["type_map"])
        config, systems = self._build_config(params)
        if source is not None:
            # A fresh fitting head does not identify the descriptor's source task.
            # Keep the local checkpoint path out of exported model metadata.
            config["model"]["info"] = {
                "adaptation_source": {
                    "head": head,
                    "revision": checkpoint_digest(source.path),
                }
            }
        run = _run_identity(config, systems)
        steps = config["training"]["numb_steps"]
        config["model"].setdefault("info", {}).update(
            adaptation_run=run, adaptation_steps=steps
        )
        latest, step = checkpoint_store(self.output_dir).latest()
        if latest is not None and step >= steps:
            _check_checkpoint(latest, step, steps, config)
            _LOG.info("Using existing training checkpoint %s", latest)
            checkpoint = str(latest)
            self._trained_task = NeuralTask(checkpoint)
            return checkpoint

        self._trained_task = None
        checkpoint = train_model(
            config, source, systems, preserve_descriptor_task=self.freeze_backbone
        )
        self._trained_task = NeuralTask(checkpoint)
        return checkpoint

    def property_task(self) -> NeuralTask:
        """Open the fitted task or a completed property model in the output directory."""
        if self._trained_task is not None:
            return self._trained_task
        expected = {
            "property_name": self.property_name,
            "task_dim": self.task_dim,
            "intensive": self.intensive,
            "numb_fparam": self.fparam_dim,
            **canonical_fields(
                self.fitting_net_params or {}, FITTING_FIELD_ALIASES["property"]
            ),
            "type": "property",
        }
        checkpoint = training_checkpoint(
            self.output_dir, step=self.max_steps, expected=expected
        )
        return NeuralTask(checkpoint)

    def evaluate(self, test_systems: str | list[str]) -> dict:
        """Score a fitted task or read unspecified target settings from a completed run."""
        return dict(
            self.property_task().evaluate(
                test_systems, include_r2=False, include_arrays=False
            )
        )
