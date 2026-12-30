# SPDX-License-Identifier: LGPL-3.0-or-later
"""Train a property head from scratch or adapt a pretrained descriptor.

Mode is selected by constructor arguments:

| Mode    | ``pretrained``   | ``freeze_backbone`` |
| ------- | ---------------- | ------------------- |
| Scratch | ``None``         | ``False``           |
| FT      | path to ckpt     | ``False``           |
| LP      | path to ckpt     | ``True``            |

MFT lives in :class:`dpa_adapt.mft.MFTFineTuner`; the sklearn-head
(frozen_sklearn strategy) lives in
:class:`dpa_adapt.finetuner.DPAFineTuner`.
"""

from __future__ import (
    annotations,
)

import copy
import json
import logging
import os
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.config.branches import (
    resolve_checkpoint_head,
)
from deepmd.config.bridging import (
    BRIDGING_OPTIONS,
    resolve_bridging_options,
    route_canonical_learned_options,
)
from deepmd.config.model import (
    FITTING_FIELD_ALIASES,
    canonical_fields,
)
from deepmd.config.type_map import (
    get_index_between_two_maps,
    map_pair_exclude_types,
)
from deepmd.pretrained.registry import (
    resolve_model_source,
)
from dpa_adapt._validation import (
    validate_fparam_dim,
)
from dpa_adapt.evaluation import (
    evaluate_checkpoint,
    expand_systems,
    latest_checkpoint,
    training_checkpoint,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.train.checkpoint import (
        TrainingSource,
    )

_LOG = logging.getLogger("dpa_adapt.trainer")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Fallback descriptor config used when pretrained=None (Scratch mode).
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
        "skip_stat": True,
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

DEFAULT_FITTING_NET = {
    "type": "property",
    "neuron": [240, 240, 240],
    "activation_function": "tanh",  # paper Table 8
    "resnet_dt": True,
    "precision": "float32",
}

_VALID_LOSSES = ("mse", "smooth_mae")


def _adaptation_model(params: dict) -> dict:
    """Express a supported bridge in the same form as a single DPA task.

    A shared descriptor requires a single learned component. Child-specific
    exclusions cannot be transferred to the whole model without changing
    the interactions of the other component.
    """
    if params.get("type") != "linear_ener":
        if "descriptor" not in params:
            raise ValueError("Adaptation requires a DPA descriptor.")
        return params

    children = params["models"]
    learned = [child for child in children if "descriptor" in child]
    inner = [child for child in children if child.get("type") == "inner_potential"]
    if (
        len(children) != 2
        or len(learned) != 1
        or len(inner) != 1
        or params.get("weights") != "sum"
    ):
        raise ValueError(
            "Adapting a linear_ener model requires the sum of one DPA model "
            "and one inner_potential."
        )
    if any(
        child.get("type_map", params["type_map"]) != params["type_map"]
        or child.get("pair_exclude_types")
        or child.get("atom_exclude_types")
        for child in children
    ):
        raise ValueError(
            "Adapting a bridged model requires a common type_map and "
            "model-level exclusions on the composition."
        )
    model = dict(learned[0])
    route_canonical_learned_options(params, model)
    for key in ("type_map", "pair_exclude_types", "atom_exclude_types", "spin"):
        if key in params:
            model[key] = params[key]
    model["bridging_method"] = inner[0].get("mode", "zbl")
    options = resolve_bridging_options(inner[0])
    model.update({f"bridging_{key}": value for key, value in options.items()})
    return model


def load_pretrained(path: str, branch: str | None) -> tuple[TrainingSource, dict, str]:
    """Select the source descriptor for both transfer and fresh property heads."""
    from deepmd.pt_expt.train.checkpoint import (
        TrainingSource,
    )

    source = TrainingSource.load(finetune_model=path)
    assert source is not None
    tasks = source.model_params.get("model_dict")
    name = resolve_checkpoint_head(tasks, branch)
    if name is None:
        return source, _adaptation_model(source.model_params), "Default"

    # RANDOM initializes a new fitting net with the first source descriptor.
    # Limit the source choices to the selected task, preserving its weight keys.
    params = tasks[name]
    script = {**source.model_params, "model_dict": {name: params}}
    return replace(source, model_params=script), _adaptation_model(params), name


def adaptation_inputs(params: dict, type_map: list[str]) -> tuple[dict, list[int]]:
    """Project the shared geometry and return the source index of each target type."""
    indices, _ = get_index_between_two_maps(params["type_map"], type_map)

    def pairs(values: list) -> list[list[int]]:
        return [list(pair) for pair in map_pair_exclude_types(values, indices)]

    descriptor = copy.deepcopy(params["descriptor"])
    if descriptor.get("exclude_types"):
        descriptor["exclude_types"] = pairs(descriptor["exclude_types"])
    shared = {"descriptor": descriptor}
    if params.get("pair_exclude_types"):
        shared["pair_exclude_types"] = pairs(params["pair_exclude_types"])
    shared.update({key: params[key] for key in BRIDGING_OPTIONS if key in params})
    return shared, indices


def train_model(config: dict, input_path: Path, source: TrainingSource | None) -> None:
    """Record the input and run property or joint training on the selected source."""
    from deepmd.config.compat import (
        update_deepmd_input,
    )
    from deepmd.dpmodel.train import (
        DEFAULT_TASK_KEY,
    )
    from deepmd.pt_expt.entrypoints.main import (
        get_trainer,
    )
    from deepmd.pt_expt.train.finetune import (
        get_finetune_rules,
    )
    from deepmd.pt_expt.train.multi_task import (
        preprocess_shared_params,
    )
    from deepmd.utils.argcheck import (
        normalize,
    )

    config["training"]["disp_file"] = str(input_path.parent / "lcurve.out")
    input_path.write_text(json.dumps(config, indent=2))
    multi_task = "model_dict" in config["model"]
    shared_links = finetune_links = None
    if multi_task:
        config["model"], shared_links = preprocess_shared_params(config["model"])
    if source is not None:
        config["model"], finetune_links = get_finetune_rules(
            source, config["model"], change_model_params=False
        )
        if not multi_task and not config["model"]["descriptor"]["trainable"]:
            # A frozen feature extractor includes the selected task's contribution.
            finetune_links[DEFAULT_TASK_KEY].reset_descriptor_task = False
    trainer = get_trainer(
        normalize(update_deepmd_input(config), multi_task=multi_task),
        source=source,
        shared_links=shared_links,
        finetune_links=finetune_links,
    )
    trainer.run()


class DPATrainer:
    """
    Train a downstream property head with a frozen or trainable descriptor.

    Parameters
    ----------
    pretrained : str or None
        Path to a DPA pretrained checkpoint (.pt). ``None`` means Scratch.
    init_branch : str
        Branch name in the checkpoint used to initialize the descriptor.
        Only consulted when ``pretrained`` is given.
    freeze_backbone : bool
        If True, freeze the descriptor (LP mode). Requires ``pretrained``.
    property_name : str
        Name of the property npy file under ``set.000/`` (e.g. ``"homo"``).
        Must be a valid Python identifier.
    task_dim : int
        Output dimensionality of the property head. Must be ``>= 1``.
    intensive : bool
        Whether the property is intensive (mean-pool) or extensive (sum).
    train_systems, valid_systems : str or list[str]
        Globs (or list of globs) resolving to deepmd/npy system directories.
        Both required.
    type_map : list[str], optional
        Element symbols, inferred from the selected pretrained task when omitted.
        Required when training from scratch.
    fitting_net_params : dict, optional
        Overrides for the property head config (shallow-merged onto the
        defaults). The defaults are ``DEFAULT_FITTING_NET`` plus
        ``property_name``, ``task_dim``, ``intensive``, ``seed``.
    learning_rate, stop_lr : float
        Exp-decay LR endpoints.
    decay_steps : int
        Steps between LR decays (DeePMD-kit ``exp`` scheduler).  Default 1000.
    warmup_steps : int
        Linear LR warmup steps (DeePMD-kit native).  0 = disabled.
    max_steps : int
        Total training steps.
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
        # ---- pretraining / freezing ----
        pretrained: str | None = None,
        init_branch: str | None = None,
        freeze_backbone: bool = False,
        # ---- downstream task ----
        property_name: str = "homo",
        task_dim: int = 1,
        intensive: bool = True,
        # ---- data ----
        train_systems: str | list | None = None,
        valid_systems: str | list | None = None,
        type_map: list | None = None,
        # ---- model overrides ----
        fitting_net_params: dict | None = None,
        fparam_dim: int = 0,
        # ---- training ----
        learning_rate: float = 1e-3,
        stop_lr: float = 1e-5,
        decay_steps: int = 1000,
        warmup_steps: int = 0,
        max_steps: int = 100_000,
        batch_size: str | int = "auto:512",
        loss_function: str = "mse",
        seed: int = 42,
        # ---- output ----
        output_dir: str = "./dpa_output",
        save_freq: int = 10_000,
        disp_freq: int = 1_000,
    ) -> None:
        # ---- validation ----
        if train_systems is None:
            raise ValueError("train_systems is required (got None).")
        if valid_systems is None:
            raise ValueError("valid_systems is required (got None).")
        if type_map is None and pretrained is None:
            raise ValueError("type_map is required when training from scratch.")
        if type_map is not None and (
            not isinstance(type_map, list)
            or not all(isinstance(name, str) for name in type_map)
        ):
            raise ValueError("type_map must be a list of element symbol strings.")
        if freeze_backbone and pretrained is None:
            raise ValueError(
                "LP requires a pretrained checkpoint to freeze. "
                "Set freeze_backbone=False for Scratch, or pass a pretrained ckpt."
            )
        if pretrained is not None:
            pretrained = resolve_model_source(os.fspath(pretrained))
            if not os.path.isfile(pretrained):
                raise ValueError(f"pretrained checkpoint not found: {pretrained!r}.")
        if not isinstance(property_name, str) or not property_name.isidentifier():
            raise ValueError(
                f"property_name must be a valid Python identifier "
                f"(no spaces or slashes); got {property_name!r}."
            )
        if not isinstance(task_dim, int) or task_dim < 1:
            raise ValueError(f"task_dim must be an int >= 1; got {task_dim!r}.")
        if loss_function not in _VALID_LOSSES:
            raise ValueError(
                f"loss_function must be one of {_VALID_LOSSES}; got {loss_function!r}."
            )
        validate_fparam_dim(fparam_dim)

        self.pretrained = pretrained
        self.init_branch = init_branch
        self.freeze_backbone = freeze_backbone
        self.property_name = property_name
        self.task_dim = task_dim
        self.intensive = intensive
        self.train_systems = train_systems
        self.valid_systems = valid_systems
        self.type_map = type_map
        self.fitting_net_params = fitting_net_params
        self.fparam_dim = fparam_dim
        self.learning_rate = learning_rate
        self.stop_lr = stop_lr
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.loss_function = loss_function
        self.seed = seed
        self.output_dir = output_dir
        self.save_freq = save_freq
        self.disp_freq = disp_freq

    # ----- mode label (debugging convenience) -----
    @property
    def mode(self) -> str:
        return "LP" if self.freeze_backbone else "FT"

    def _build_fitting_net(self) -> dict:
        fn = copy.deepcopy(DEFAULT_FITTING_NET)
        fn.update(
            {
                "property_name": self.property_name,
                "task_dim": self.task_dim,
                "intensive": self.intensive,
                "seed": self.seed,
            }
        )
        if self.fparam_dim > 0:
            fn["numb_fparam"] = self.fparam_dim
        if self.fitting_net_params:
            aliases = FITTING_FIELD_ALIASES["property"]
            fn.update(canonical_fields(self.fitting_net_params, aliases))
        return fn

    def _build_config(self, params: dict | None = None) -> dict:
        train_sys = expand_systems(self.train_systems, "train_systems")
        valid_sys = expand_systems(self.valid_systems, "valid_systems")
        if params is None:
            model = {"descriptor": copy.deepcopy(DPA3_DESCRIPTOR_DEFAULT)}
        else:
            model, _ = adaptation_inputs(params, self.type_map)
            model["finetune_head"] = "RANDOM"
        model["type_map"] = self.type_map
        model["descriptor"].update(trainable=not self.freeze_backbone, seed=self.seed)
        model["fitting_net"] = self._build_fitting_net()

        return {
            "model": model,
            "loss": {
                "type": "property",
                "loss_func": self.loss_function,
                "metric": ["mae", "rmse"],
            },
            "learning_rate": {
                "type": "exp",
                "start_lr": self.learning_rate,
                "stop_lr": self.stop_lr,
                "decay_steps": self.decay_steps,
                **(
                    {"warmup_steps": self.warmup_steps} if self.warmup_steps > 0 else {}
                ),
            },
            "training": {
                "training_data": {
                    "systems": train_sys,
                    "batch_size": self.batch_size,
                },
                "validation_data": {
                    "systems": valid_sys,
                    "batch_size": self.batch_size,
                },
                "numb_steps": self.max_steps,
                "seed": self.seed,
                # Paper qm9_gap: gradient_max_norm=5.0 (gradient clipping).
                "gradient_max_norm": 5.0,
                "disp_freq": self.disp_freq,
                "save_freq": self.save_freq,
                "save_ckpt": os.path.join(self.output_dir, "model.ckpt"),
            },
        }

    # ----- fparam validation -----
    @staticmethod
    def _validate_fparam(systems_spec: str | list[str], fparam_dim: int) -> None:
        """Check that every set.* directory contains fparam.npy with correct shape.

        Parameters
        ----------
        systems_spec : str or list[str]
            Glob patterns or paths to system directories.
        fparam_dim : int
            Expected second dimension of the fparam array (must be > 0).

        Raises
        ------
        DPADataError
            If any set.* directory is missing fparam.npy or its shape[1]
            does not match *fparam_dim*.
        """
        import glob

        import numpy as np

        from dpa_adapt.data.errors import (
            DPADataError,
        )

        system_dirs = expand_systems(systems_spec, "fparam systems")
        for sys_dir in system_dirs:
            set_dirs = sorted(glob.glob(os.path.join(sys_dir, "set.*")))
            for sd in set_dirs:
                fpath = os.path.join(sd, "fparam.npy")
                if not os.path.isfile(fpath):
                    raise DPADataError(
                        f"fparam_dim={fparam_dim} but {fpath} is missing. "
                        f"Every set.* directory under {sys_dir} must contain "
                        f"fparam.npy of shape (n_frames, {fparam_dim})."
                    )
                shape = np.load(fpath).shape
                if len(shape) != 2:
                    raise DPADataError(
                        f"fparam.npy at {fpath} has shape {shape}; expected a "
                        f"2-D array (n_frames, {fparam_dim})."
                    )
                if shape[1] != fparam_dim:
                    raise DPADataError(
                        f"fparam.npy at {fpath} has shape {shape} "
                        f"but fparam_dim={fparam_dim}. "
                        f"Expected shape (n_frames, {fparam_dim})."
                    )
                # Preflight: one fparam row per frame (coord.npy frame count).
                coord_path = os.path.join(sd, "coord.npy")
                if os.path.isfile(coord_path):
                    n_frames = np.load(coord_path, mmap_mode="r").shape[0]
                    if shape[0] != n_frames:
                        raise DPADataError(
                            f"fparam.npy at {fpath} has {shape[0]} rows but set "
                            f"{sd} has {n_frames} frames (coord.npy); expected "
                            f"one fparam row per frame."
                        )

    # ----- fit -----
    def fit(self) -> str:
        """
        Train a downstream property model.

        Returns
        -------
        str
            Path to the final ``model.ckpt-<step>.pt``.

        Notes
        -----
        Idempotency: training is skipped if a checkpoint at step
        ``>= max_steps`` exists in ``output_dir``. If ``max_steps`` is
        increased between runs (i.e. only a shorter checkpoint exists),
        training is restarted from ``pretrained`` — checkpoint resumption is
        not supported.
        """
        os.makedirs(self.output_dir, exist_ok=True)

        latest, step = latest_checkpoint(self.output_dir)
        if latest is not None and step >= self.max_steps:
            _LOG.info("Using existing training checkpoint %s", latest)
            return str(latest)

        if self.fparam_dim > 0:
            self._validate_fparam(self.train_systems, self.fparam_dim)
            if self.valid_systems is not None:
                self._validate_fparam(self.valid_systems, self.fparam_dim)

        source = params = None
        if self.pretrained is not None:
            source, params, _ = load_pretrained(self.pretrained, self.init_branch)
            if self.type_map is None:
                self.type_map = list(params["type_map"])
        config = self._build_config(params)
        output = Path(self.output_dir)
        for label, group in (("train", "training_data"), ("valid", "validation_data")):
            systems = config["training"][group]["systems"]
            (output / f"manifest_{label}.txt").write_text("\n".join(systems) + "\n")

        train_model(config, output / "input.json", source)
        return training_checkpoint(self.output_dir)

    def evaluate(self, test_systems: str | list[str]) -> dict:
        """Return MAE, RMSE and the counts of frames and systems across the test set."""
        result = evaluate_checkpoint(
            training_checkpoint(self.output_dir),
            expand_systems(test_systems, "test_systems"),
        )
        return {key: result[key] for key in ("mae", "rmse", "n_frames", "n_systems")}
