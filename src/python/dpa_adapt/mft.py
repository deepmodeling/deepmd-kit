# SPDX-License-Identifier: LGPL-3.0-or-later
"""Joint adaptation of an auxiliary energy model and a downstream task."""

from __future__ import (
    annotations,
)

import copy
from collections.abc import (
    MutableMapping,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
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
from deepmd.data.config import (
    BatchRule,
)
from deepmd.dpmodel.elements.output_bias import (
    remap_preset_out_bias,
)
from deepmd.dpmodel.elements.type_map import (
    map_atom_exclude_types,
)
from deepmd.train.prepare.inheritance import (
    project_network,
)
from dpa_adapt._validation import (
    validate_fparam_dim,
    validate_property,
)
from dpa_adapt.evaluation import (
    DotDict,
    NeuralTask,
)
from dpa_adapt.training import (
    TrainingSchedule,
    adaptation_inputs,
    load_pretrained,
    prepare_data_split,
    property_fitting_net,
    property_loss,
    resolve_pretrained,
    train_model,
    training_checkpoint,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
    )
    from pathlib import (
        Path,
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


class _InheritedFitting(MutableMapping[str, Any]):
    """An editable view that distinguishes replacement from nested mutation.

    Assigning a whole field makes it explicit even if its value equals the
    source. Edits within an inherited list are compared with the original
    snapshot, independently of the checkpoint selected for training.
    """

    def __init__(self, source: dict) -> None:
        self._settings = copy.deepcopy(source)
        self._inherited = source.copy()

    def __len__(self) -> int:
        return len(self._settings)

    def __iter__(self) -> Iterator[str]:
        return iter(self._settings)

    def __getitem__(self, key: str) -> Any:
        return self._settings[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._inherited.pop(key, None)
        self._settings[key] = value

    def __delitem__(self, key: str) -> None:
        del self._settings[key]

    def __ior__(self, other: Mapping) -> Self:
        self.update(other)
        return self

    def overrides(self) -> dict:
        return {
            key: value
            for key, value in self.items()
            if key not in self._inherited or value != self._inherited[key]
        }


def _energy_settings(settings: dict, default_kind: str = "ener") -> dict:
    """Resolve energy head aliases before merging a source and overrides."""
    kind = settings.get("type", default_kind)
    if kind in FITTING_TYPE_ALIASES["dpa4_ener"]:
        kind = "dpa4_ener"
    if kind not in ("ener", "dpa4_ener"):
        raise ValueError(f"MFT requires an auxiliary energy fitting, got {kind!r}.")
    return canonical_fields(settings, FITTING_FIELD_ALIASES[kind])


class MFTFineTuner(TrainingSchedule):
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
        Shared element order covering both datasets. Defaults to the selected
        energy task's type map.
    fitting_net_params : dict, optional
        Overrides for the selected energy fitting network. The resulting
        architecture must match its pretrained weights. Supply ``atom_ener``
        in the shared type order or use ``[]`` to disable subtraction at the
        zero descriptor. Omitted references follow the checkpoint elements.
        Replacing a list explicitly, even with an equal list, uses the shared
        order. An energy downstream task uses the same fitting configuration.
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
        Average atomic contributions within each frame for an intensive
        property or sum them for an extensive property.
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
        Default for both branches of energy adaptation.
    aux_batch_size, downstream_batch_size : str | int, optional
        Branch batch sizes. For a property task these default to ``auto:128``
        and ``auto:512``, respectively.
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
        pretrained: str | Path,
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
            validate_property(property_name, task_dim)
        validate_fparam_dim(fparam_dim)
        try:
            aux_prob = float(aux_prob)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"aux_prob must be a number in [0, 1]; got {aux_prob!r}."
            ) from exc
        if not 0.0 <= aux_prob <= 1.0:
            raise ValueError(f"aux_prob must be in [0, 1]; got {aux_prob!r}.")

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
        self.type_map = type_map
        self.pretrained = pretrained
        self.aux_branch = aux_branch
        self.aux_prob = aux_prob
        self._fitting_net_params: MutableMapping[str, Any] | None = fitting_net_params
        self.downstream_task_type = downstream_task_type
        self.property_name = property_name
        self.task_dim = task_dim
        self.intensive = intensive
        self.batch_size = batch_size
        self.aux_batch_size = aux_batch_size
        self.downstream_batch_size = downstream_batch_size
        self.fparam_dim = fparam_dim

        self.train_data = None
        self.aux_data = None
        self.valid_data = None
        self._trained_task: NeuralTask | None = None

    @property
    def fitting_net_params(self) -> MutableMapping[str, Any]:
        """Return explicit settings or an isolated editable view of the source head."""
        if self._fitting_net_params is None:
            _, params, _ = load_pretrained(
                resolve_pretrained(self.pretrained), self.aux_branch
            )
            self._fitting_net_params = _InheritedFitting(params["fitting_net"])
        return self._fitting_net_params

    @fitting_net_params.setter
    def fitting_net_params(self, value: MutableMapping[str, Any] | None) -> None:
        self._fitting_net_params = value

    def fitting_net_overrides(self, source: dict) -> dict:
        """Return explicit settings normalized for the selected energy head."""
        settings = self._fitting_net_params
        if isinstance(settings, _InheritedFitting):
            settings = settings.overrides()
        return _energy_settings(settings or {}, source.get("type", "ener"))

    def _energy_head(self, params: dict, indices: list[int] | None) -> dict:
        """Keep the selected energy model and give the target its own task identity."""
        if "use_srtab" in params and params["type_map"] != self.type_map:
            raise ValueError(
                "MFT with use_srtab requires the checkpoint type_map in its original "
                "order because each table column represents a fixed element pair."
            )
        source = _energy_settings(params.get("fitting_net", {}))
        fitting = project_network(
            "fitting_net",
            copy.deepcopy(source),
            self.fitting_net_overrides(source),
            params["type_map"],
            self.type_map,
            indices,
        )

        # Preserve long-range and switched pair terms. The task identity and
        # observed species belong to the target data.
        head = {
            key: value
            for key, value in params.items()
            if key not in ("task", "model_branch_alias", "info")
        }
        head["finetune_head"] = self.aux_branch
        head["fitting_net"] = fitting
        if indices is not None and params.get("atom_exclude_types"):
            head["atom_exclude_types"] = map_atom_exclude_types(
                params["atom_exclude_types"], indices
            )
        if indices is not None and params.get("preset_out_bias"):
            preset = normalize_preset_out_bias(
                params["preset_out_bias"], params["type_map"]
            )
            head["preset_out_bias"] = remap_preset_out_bias(preset, indices)
        return head

    def _batch_sizes(self) -> tuple[str | int, str | int]:
        """Resolve and validate auxiliary and downstream batch-size rules."""
        is_property = self.downstream_task_type == "property"
        aux_batch = self.aux_batch_size
        downstream_batch = self.downstream_batch_size
        if aux_batch is None:
            aux_batch = "auto:128" if is_property else self.batch_size
        if downstream_batch is None:
            downstream_batch = "auto:512" if is_property else self.batch_size
        BatchRule.parse(aux_batch)
        BatchRule.parse(downstream_batch)
        return aux_batch, downstream_batch

    def _build_config(self, params: dict) -> dict:
        inputs, indices = adaptation_inputs(params, self.type_map, trainable=True)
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
                "fitting_net": property_fitting_net(
                    self.property_name,
                    self.task_dim,
                    intensive=self.intensive,
                    seed=self.seed,
                    fparam_dim=self.fparam_dim,
                    overrides={"dim_case_embd": 31},
                ),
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

        aux_batch, downstream_batch = self._batch_sizes()
        downstream_prob = (1.0 - self.aux_prob) if is_property else 1.0

        config = self.training_options(property_task=is_property)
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
                "shared_descriptor": descriptor,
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
        """Fit on downstream and auxiliary systems with optional downstream validation."""
        aux_batch, downstream_batch = self._batch_sizes()
        train_cfg, train_systems = prepare_data_split(
            train_data,
            "train_data",
            batch_size=downstream_batch,
            fparam_dim=self.fparam_dim,
        )
        aux_cfg, aux_systems = prepare_data_split(
            aux_data, "aux_data", batch_size=aux_batch
        )
        self.train_data = train_cfg["systems"]
        self.aux_data = aux_cfg["systems"]
        selected = {"training_data": train_systems, "aux_data": aux_systems}
        self.valid_data = None
        if valid_data is not None:
            valid_cfg, valid_systems = prepare_data_split(
                valid_data,
                "valid_data",
                batch_size=downstream_batch,
                fparam_dim=self.fparam_dim,
            )
            self.valid_data = valid_cfg["systems"]
            selected["validation_data"] = valid_systems
        source, params, self.aux_branch = load_pretrained(
            resolve_pretrained(self.pretrained), self.aux_branch
        )
        if self._fitting_net_params is None:
            self._fitting_net_params = _InheritedFitting(params["fitting_net"])
        if not self.type_map:
            self.type_map = list(params["type_map"])
        config = self._build_config(params)
        downstream = config["model"]["model_dict"][self.downstream_head]
        downstream.setdefault("info", {})["adaptation_steps"] = self.max_steps
        self._trained_task = None
        checkpoint = train_model(config, source, selected)
        self._trained_task = NeuralTask(
            checkpoint, self.downstream_head, self.downstream_task_type
        )

    @property
    def downstream_head(self) -> str:
        """Return the task name used by the shared training configuration."""
        return "property" if self.downstream_task_type == "property" else "DOWNSTREAM"

    def checkpoint(self) -> str:
        """Locate the final checkpoint of this joint training run."""
        if self._trained_task is not None:
            return self._trained_task.checkpoint
        expected = {
            "type": self.downstream_task_type,
            "property_name": self.property_name,
            "task_dim": self.task_dim,
            "intensive": self.intensive,
            "numb_fparam": self.fparam_dim,
        }
        if self.downstream_task_type == "ener" and not self.fparam_dim:
            # The auxiliary energy head supplies its own condition width.
            del expected["numb_fparam"]
        return training_checkpoint(
            self.output_dir,
            step=self.max_steps,
            expected=expected,
            head=self.downstream_head,
        )

    def downstream_task(self) -> NeuralTask:
        """Identify the selected task in the final joint checkpoint."""
        if self._trained_task is not None:
            return self._trained_task
        return NeuralTask(
            self.checkpoint(), self.downstream_head, self.downstream_task_type
        )

    def evaluate(self, test_data: str | list[str]) -> DotDict:
        """Evaluate the downstream property or total energy over all test frames."""
        return self.downstream_task().evaluate(test_data, include_r2=False)

    def predict(self, test_data: str | list[str]) -> DotDict:
        """Predict the property of each frame. Neural prediction requires task labels."""
        return self.downstream_task().predict(test_data)
