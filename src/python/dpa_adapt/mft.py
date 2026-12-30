# SPDX-License-Identifier: LGPL-3.0-or-later
"""Joint adaptation of an auxiliary energy model and a downstream task."""

import copy
import os
from pathlib import (
    Path,
)

from deepmd.components import (
    FITTING_TYPE_ALIASES,
)
from deepmd.config.model import (
    FITTING_FIELD_ALIASES,
    canonical_fields,
)
from deepmd.config.output_bias import (
    normalize_preset_out_bias,
)
from deepmd.dpmodel.elements.output_bias import (
    remap_preset_out_bias,
)
from deepmd.dpmodel.elements.type_map import (
    map_atom_exclude_types,
    resolve_atom_ener,
)
from dpa_adapt._validation import (
    validate_fparam_dim,
)
from dpa_adapt.evaluation import (
    DotDict,
    checkpoint_store,
    evaluate_checkpoint,
    expand_systems,
)
from dpa_adapt.trainer import (
    adaptation_inputs,
    load_pretrained,
    property_fitting_net,
    property_loss,
    train_model,
    training_options,
    training_systems,
)

_ENER_LOSS = {
    "type": "ener",
    "start_pref_e": 0.2,
    "limit_pref_e": 20,
    "start_pref_f": 100,
    "limit_pref_f": 60,
    "start_pref_v": 0.02,
    "limit_pref_v": 1,
}


class MFTFineTuner:
    """
    Jointly optimize a downstream property or energy head and an auxiliary
    force-field head on a shared DPA descriptor (arXiv:2601.08486).

    Parameters
    ----------
    pretrained : str
        Path to the DPA pretrained checkpoint (.pt).
    aux_branch : str
        Branch name in the checkpoint to initialize the aux head.
        Use ``Default`` for a single-task model.
    aux_prob : float
        Sampling weight of the auxiliary task, in [0, 1]. The downstream
        weight is ``1 - aux_prob`` for property tasks and 1 for energy tasks.
    type_map : list[str], optional
        The global (shared) type map for MFT training. Both the aux and
        downstream branches share a single descriptor, which uses this
        type_map to map element symbols to integer indices. It must be a
        superset (union) of the elements appearing in both datasets. When
        omitted, it is inferred from the selected pretrained task.
    fitting_net_params : dict, optional
        Overrides for the selected energy fitting network. The resulting
        architecture must match its pretrained weights. Supply ``atom_ener``
        in the shared type order or use ``[]`` to disable subtraction at the
        zero descriptor. Omitted references follow the checkpoint elements.
    downstream_task_type : str
        A ``"property"`` task learns a fresh fitting net with a property-only
        loss. An ``"ener"`` task starts from the auxiliary energy fitting net
        and uses energy, force and virial supervision.
    property_name : str, optional
        Required when ``downstream_task_type="property"``. Name of the
        per-system property file (e.g. ``"homo"`` reads ``set.*/homo.npy``).
        Must be a valid Python identifier.
    task_dim : int
        Output dimensionality of the property head. Default ``1``.
    intensive : bool
        Whether the property is intensive (mean-pool) or extensive (sum).
        Default ``True`` (correct for HOMO/LUMO and most molecular
        properties).
    learning_rate : float
        Initial learning rate.
    stop_lr : float
        Final learning rate.
    decay_steps : int
        Steps between LR decays for the ``exp`` scheduler (deepmd-kit native).
        Default 1000 (property mode) or 5000 (ener mode).
    warmup_steps : int
        Linear LR warmup steps (deepmd-kit native).  0 = disabled.
    max_steps : int
        Total training steps.
    batch_size : str | int
        Batch size (e.g. "auto:32" or 32).
    seed : int
        Random seed.
    fparam_dim : int
        Number of downstream frame parameters. A positive value must match
        the auxiliary fitting network's ``numb_fparam`` for an energy task.
    output_dir : str
        Directory for checkpoints and logs.
    save_freq : int
        Checkpoint save interval (steps).
    disp_freq : int
        Log display interval (steps).
    """

    def __init__(
        self,
        pretrained: str,
        aux_branch: str = "Default",
        aux_prob: float = 0.5,
        type_map: list[str] | None = None,
        fitting_net_params: dict | None = None,
        downstream_task_type: str = "property",
        property_name: str | None = None,
        task_dim: int = 1,
        intensive: bool = True,
        learning_rate: float = 1e-3,
        stop_lr: float = 1e-5,
        decay_steps: int | None = None,
        warmup_steps: int = 0,
        max_steps: int = 50000,
        batch_size: str | int = "auto:32",
        aux_batch_size: str | int | None = None,
        downstream_batch_size: str | int | None = None,
        seed: int = 42,
        fparam_dim: int = 0,
        output_dir: str = "./mft_output",
        save_freq: int = 10000,
        disp_freq: int = 1000,
    ) -> None:
        if downstream_task_type not in ("ener", "property"):
            raise ValueError(
                f"downstream_task_type must be 'ener' or 'property'; "
                f"got {downstream_task_type!r}."
            )
        if downstream_task_type == "property":
            if not isinstance(property_name, str) or not property_name.isidentifier():
                raise ValueError(
                    "property_name is required when "
                    "downstream_task_type='property' and must be a valid "
                    f"Python identifier; got {property_name!r}."
                )
            if not isinstance(task_dim, int) or task_dim < 1:
                raise ValueError(f"task_dim must be an int >= 1; got {task_dim!r}.")
        validate_fparam_dim(fparam_dim)
        try:
            aux_prob = float(aux_prob)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"aux_prob must be a number in [0, 1]; got {aux_prob!r}."
            ) from exc
        if not 0.0 <= aux_prob <= 1.0:
            raise ValueError(f"aux_prob must be in [0, 1]; got {aux_prob!r}.")

        self.type_map = type_map
        self.pretrained = os.fspath(pretrained)
        self.aux_branch = aux_branch
        self.aux_prob = aux_prob
        self._fitting_net_params = fitting_net_params
        self._fitting_defaults: dict = {}
        self.downstream_task_type = downstream_task_type
        self.property_name = property_name
        self.task_dim = task_dim
        self.intensive = intensive
        self.learning_rate = learning_rate
        self.stop_lr = stop_lr
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.aux_batch_size = aux_batch_size
        self.downstream_batch_size = downstream_batch_size
        self.seed = seed
        self.fparam_dim = fparam_dim
        self.output_dir = output_dir
        self.save_freq = save_freq
        self.disp_freq = disp_freq

        self.train_data = None
        self.aux_data = None
        self.valid_data = None

    @property
    def fitting_net_params(self) -> dict:
        """Read the auxiliary fitting configuration only when needed."""
        if self._fitting_net_params is None:
            if not self._fitting_defaults:
                _, params, _ = load_pretrained(self.pretrained, self.aux_branch)
                self._fitting_defaults = params["fitting_net"]
            self._fitting_net_params = self._fitting_defaults.copy()
        return self._fitting_net_params

    @fitting_net_params.setter
    def fitting_net_params(self, value: dict | None) -> None:
        # An in-place merge writes the same dictionary back to the property.
        if value is None or value is not self._fitting_net_params:
            self._fitting_defaults = {}
        self._fitting_net_params = value

    def fitting_net_overrides(self, source: dict) -> dict:
        """Identify user assignments and in-place edits to inherited fields.

        A replacement list uses target element order even when its values
        equal the source list. A retained list can also be edited in place,
        so compare it with the checkpoint used for this training run.
        """
        return {
            key: value
            for key, value in (self._fitting_net_params or {}).items()
            if key not in self._fitting_defaults
            or value is not self._fitting_defaults[key]
            or value != source.get(key)
        }

    def _energy_head(self, params: dict, indices: list[int]) -> dict:
        """Retain the selected potential while assigning the target task its own identity."""
        if "use_srtab" in params and params["type_map"] != self.type_map:
            raise ValueError(
                "MFT with use_srtab requires the checkpoint type_map in its original "
                "order because each table column represents a fixed element pair."
            )
        source = params.get("fitting_net", {})
        overrides = self.fitting_net_overrides(source)
        fitting = {}
        for options in (source, overrides):
            kind = options.get("type", fitting.get("type", "ener"))
            if kind in FITTING_TYPE_ALIASES["dpa4_ener"]:
                kind = "dpa4_ener"
            if kind not in ("ener", "dpa4_ener"):
                raise ValueError(
                    f"MFT requires an auxiliary energy fitting, got {kind!r}."
                )
            fitting.update(canonical_fields(options, FITTING_FIELD_ALIASES[kind]))

        # Preserve long-range and switched pair terms. The task identity and
        # observed species belong to the target data.
        head = {
            key: value
            for key, value in params.items()
            if key not in ("task", "model_branch_alias", "info")
        }
        head["finetune_head"] = self.aux_branch
        head["fitting_net"] = fitting
        if "atom_ener" in fitting:
            fitting["atom_ener"] = resolve_atom_ener(
                source.get("atom_ener"),
                overrides,
                self.type_map,
                indices if params["type_map"] != self.type_map else None,
            )
        if params.get("atom_exclude_types"):
            head["atom_exclude_types"] = map_atom_exclude_types(
                params["atom_exclude_types"], indices
            )
        if params.get("preset_out_bias") and params["type_map"] != self.type_map:
            preset = normalize_preset_out_bias(
                params["preset_out_bias"], params["type_map"]
            )
            head["preset_out_bias"] = remap_preset_out_bias(preset, indices)
        return head

    def _build_config(self, params: dict) -> dict:
        inputs, indices = adaptation_inputs(params, self.type_map)
        descriptor = inputs.pop("descriptor")
        is_property = self.downstream_task_type == "property"
        downstream_key = self.downstream_head
        if self.aux_branch == downstream_key:
            raise ValueError(
                f"Auxiliary and downstream tasks both use {downstream_key!r}."
            )
        shared = {**inputs, "type_map": "type_map", "descriptor": "shared_descriptor"}
        if "data_stat_protect" in params:
            shared["data_stat_protect"] = params["data_stat_protect"]
        aux_head = {**self._energy_head(params, indices), **shared}
        if is_property:
            downstream_head = {
                **shared,
                "finetune_head": "RANDOM",
                "fitting_net": property_fitting_net(self, {"dim_case_embd": 31}),
            }
            downstream_loss = property_loss()
        else:
            width = aux_head["fitting_net"].get("numb_fparam", 0)
            if self.fparam_dim > 0 and self.fparam_dim != width:
                raise ValueError(
                    "Energy MFT reuses the auxiliary fitting network with "
                    f"numb_fparam={width}, incompatible with fparam_dim={self.fparam_dim}."
                )
            downstream_head = copy.deepcopy(aux_head)
            downstream_loss = dict(_ENER_LOSS)

        aux_batch = self.aux_batch_size or (
            "auto:128" if is_property else self.batch_size
        )
        downstream_batch = self.downstream_batch_size or (
            "auto:512" if is_property else self.batch_size
        )
        downstream_prob = (1.0 - self.aux_prob) if is_property else 1.0

        config = training_options(self, property_task=is_property)
        training = config["training"]
        training["model_prob"] = {
            self.aux_branch: self.aux_prob,
            downstream_key: downstream_prob,
        }
        training["data_dict"] = {
            self.aux_branch: {
                "training_data": {"systems": self.aux_data, "batch_size": aux_batch}
            },
            downstream_key: {
                "training_data": {
                    "systems": self.train_data,
                    "batch_size": downstream_batch,
                }
            },
        }
        if self.valid_data is not None:
            training["data_dict"][downstream_key]["validation_data"] = {
                "systems": self.valid_data,
                "batch_size": downstream_batch,
            }

        config["model"] = {
            "shared_dict": {
                "shared_descriptor": {**descriptor, "trainable": True},
                "type_map": self.type_map,
            },
            "model_dict": {self.aux_branch: aux_head, downstream_key: downstream_head},
        }
        config["loss_dict"] = {
            self.aux_branch: dict(_ENER_LOSS),
            downstream_key: downstream_loss,
        }
        return config

    def fit(
        self,
        train_data: str | list[str],
        aux_data: str | list[str],
        valid_data: str | list[str] | None = None,
    ) -> None:
        """Fit the shared descriptor using the downstream and auxiliary systems."""
        self.train_data = training_systems(train_data, "train_data", self.fparam_dim)
        self.aux_data = expand_systems(aux_data, "aux_data")
        self.valid_data = (
            training_systems(valid_data, "valid_data", self.fparam_dim)
            if valid_data is not None
            else None
        )
        source, params, self.aux_branch = load_pretrained(
            self.pretrained, self.aux_branch
        )
        if self._fitting_net_params is None:
            self._fitting_defaults = params["fitting_net"]
        if not self.type_map:
            self.type_map = list(params["type_map"])
        config = self._build_config(params)
        output = Path(self.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        train_model(config, output / "mft_input.json", source)

    @property
    def downstream_head(self) -> str:
        """Return the task name used by the shared training configuration."""
        return "property" if self.downstream_task_type == "property" else "DOWNSTREAM"

    def checkpoint(self) -> str:
        """Locate the final checkpoint of this joint training run."""
        path = checkpoint_store(self.output_dir).path_for(self.max_steps)
        if not path.is_file():
            raise RuntimeError(
                f"Expected checkpoint {path} not found. Call fit() first."
            )
        return str(path)

    def evaluate(self, test_data: str | list[str]) -> DotDict:
        """Evaluate the downstream property or total energy over all test frames."""
        return evaluate_checkpoint(
            self.checkpoint(),
            expand_systems(test_data, "test_data"),
            head=self.downstream_head,
        )

    def predict(self, test_data: str | list[str]) -> DotDict:
        """Return frame-level predictions and labels from the downstream property head."""
        if self.downstream_task_type != "property":
            raise RuntimeError(
                "MFT predict() is only supported for downstream_task_type='property'. "
                "Use evaluate() for energy-mode MFT."
            )
        return self.evaluate(test_data)
