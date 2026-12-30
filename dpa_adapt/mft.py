# SPDX-License-Identifier: LGPL-3.0-or-later
import os
from pathlib import (
    Path,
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
)
from dpa_adapt.trainer import (
    DPATrainer,
    load_pretrained,
    train_model,
)
from dpa_adapt.utils.dotdict import (
    DotDict,
)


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
        decay_steps: int | None = None,  # None → auto: 1000 for property, 5000 for ener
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
        self.pretrained = resolve_model_source(os.fspath(pretrained))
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

        # populated by fit()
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

    def fit(
        self,
        train_data: str | list[str],
        aux_data: str | list[str],
        valid_data: str | list[str] | None = None,
    ) -> None:
        """Fit the shared descriptor using the downstream and auxiliary systems."""
        from dpa_adapt.config.manager import (
            MFTConfigManager,
        )

        self.train_data = expand_systems(train_data, "train_data")
        self.aux_data = expand_systems(aux_data, "aux_data")
        self.valid_data = (
            expand_systems(valid_data, "valid_data") if valid_data is not None else None
        )
        if self.fparam_dim > 0:
            DPATrainer._validate_fparam(self.train_data, self.fparam_dim)
            if self.valid_data is not None:
                DPATrainer._validate_fparam(self.valid_data, self.fparam_dim)

        source, params, self.aux_branch = load_pretrained(
            self.pretrained, self.aux_branch
        )
        if self._fitting_net_params is None:
            self._fitting_defaults = params["fitting_net"]
        if not self.type_map:
            self.type_map = list(params["type_map"])
        config = MFTConfigManager(self).build(params)
        output = Path(self.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        train_model(config, output / "mft_input.json", source)

    @property
    def downstream_head(self) -> str:
        """Return the task name used by the shared training configuration."""
        return "property" if self.downstream_task_type == "property" else "DOWNSTREAM"

    def checkpoint(self) -> str:
        """Locate the final checkpoint of this joint training run."""
        from deepmd.train.storage import (
            CheckpointStore,
        )

        store = CheckpointStore(Path(self.output_dir) / "model.ckpt")
        path = store.path_for(self.max_steps)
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
