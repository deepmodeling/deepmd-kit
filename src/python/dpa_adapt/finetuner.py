# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt a DPA descriptor with a scikit-learn regressor or a DeePMD fitting head."""

from __future__ import (
    annotations,
)

import os
from functools import (
    partial,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Self,
)

from dpa_adapt._validation import (
    STRATEGIES,
    validate_fparam_dim,
    validate_pooling,
)
from dpa_adapt.data.loader import (
    load_data,
)
from dpa_adapt.descriptors import (
    DescriptorExtractor,
)
from dpa_adapt.evaluation import (
    DotDict,
    NeuralTask,
)
from dpa_adapt.predictor import (
    FittedRegressor,
)

if TYPE_CHECKING:
    import numpy as np
    from sklearn.pipeline import (
        Pipeline,
    )


class DPAFineTuner:
    """Fit a frame property using a pretrained DPA descriptor.

    Use frozen_sklearn for a scikit-learn regressor on fixed features.
    For a neural property head, frozen_head keeps the descriptor fixed and
    finetune updates it jointly with the fitting network. Joint training
    (mft) also samples an auxiliary energy task.

    Parameters
    ----------
    pretrained : str
        Path to the pretrained DPA checkpoint (``.pt``).
    model_branch : str or None
        Multi-task branch for descriptor extraction or single-task adaptation.
    predictor : str
        Scikit-learn estimator, one of ``"rf"``, ``"linear"`` /
        ``"ridge"``, or ``"mlp"``.
    pooling : str
        (frozen_sklearn only) Descriptor pooling: ``"mean"`` (default),
        ``"sum"``, ``"mean+std"``, or ``"mean+std+max+min"``.
    seed : int
        Random seed for the head or for full training.
    strategy : str
        ``"frozen_sklearn"`` (default), ``"frozen_head"``, ``"finetune"``,
        or ``"mft"``.

    property_name : str
        Filename stem of the neural property target in each data set.
        For a scikit-learn regressor, supply target_key or labels to fit().
    task_dim : int
        Output dimensionality of the property fitting net.
    intensive : bool
        Average atomic contributions within each frame for an intensive
        property or sum them for an extensive property.
    init_branch : str or None
        Override ``model_branch`` for single-task adaptation.
    learning_rate, stop_lr : float
        Start and end points of the exponential learning-rate schedule.
    decay_steps : int or None
        Steps between LR decays for the ``exp`` scheduler (DeePMD-kit
        native).  ``None`` (default) auto-selects: 1000 for
        ``frozen_head``/``finetune``; 1000 for MFT property mode,
        5000 for MFT ener mode.
    warmup_steps : int
        Linear LR warmup steps (deepmd-kit native).  0 = disabled.
    max_steps : int
        Total neural training steps.
    batch_size : str or int
        DeePMD-kit batch-size spec (e.g. ``"auto:512"`` or 128).
    loss_function : str
        ``"mse"`` or ``"smooth_mae"`` for ``frozen_head`` and ``finetune``.
    fitting_net_params : dict or None
        Overrides for the neural property head in single-task training or
        the auxiliary energy head in joint training. A downstream energy
        task reuses the auxiliary head configuration.
    fparam_dim : int
        Dimension of per-frame context features (e.g. temperature,
        humidity).  When > 0, ``set.*/fparam.npy`` of shape
        ``(n_frames, fparam_dim)`` is read automatically for all
        strategies. The scikit-learn pipeline scales raw conditions in file
        order with the pooled descriptors. For an MFT energy task, a positive value must
        match the pretrained energy head's ``numb_fparam``. Default 0.
    output_dir : str
        Directory for training inputs, checkpoints and logs.
    save_freq, disp_freq : int
        Checkpoint save and log-display intervals (steps).

    aux_branch : str
        (MFT only) Pre-trained branch for the auxiliary force/energy head.
    aux_prob : float
        (MFT only) Sampling weight of the auxiliary task.
    type_map : list[str] or None
        Neural training defaults to the selected source task's element order.
        Joint training requires an order covering both datasets. Fixed features
        use the data's element names, falling back to this order for unnamed
        types. The checkpoint must cover all supplied elements.
    downstream_task_type : str
        (MFT only) Task type of the downstream head (``"property"`` etc.).
    aux_batch_size : str or int or None
        Auxiliary batch size. Defaults to ``auto:128`` for a property task or
        ``batch_size`` for an energy task.
    downstream_batch_size : str or int or None
        Downstream batch size. Defaults to ``auto:512`` for a property task or
        ``batch_size`` for an energy task.
    """

    def __init__(
        self,
        pretrained: str,
        model_branch: str | None = None,
        predictor: str = "rf",
        pooling: str = "mean",
        seed: int = 42,
        strategy: str = "frozen_sklearn",
        property_name: str = "property",
        task_dim: int = 1,
        intensive: bool = True,
        init_branch: str | None = None,
        learning_rate: float = 1e-3,
        stop_lr: float = 1e-5,
        decay_steps: int | None = None,
        warmup_steps: int = 0,
        max_steps: int = 100_000,
        batch_size: str | int = "auto:512",
        loss_function: str = "mse",
        fitting_net_params: dict | None = None,
        fparam_dim: int = 0,
        output_dir: str = "./dpa_output",
        save_freq: int = 10_000,
        disp_freq: int = 1_000,
        aux_branch: str = "Default",
        aux_prob: float = 0.5,
        type_map: list[str] | None = None,
        downstream_task_type: str = "property",
        aux_batch_size: str | int | None = None,
        downstream_batch_size: str | int | None = None,
    ) -> None:
        validate_pooling(pooling)
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        validate_fparam_dim(fparam_dim)

        self.strategy = strategy
        self.pretrained = os.fspath(pretrained)
        self.model_branch = model_branch
        self.predictor_type = predictor
        self.pooling = pooling
        self.seed = seed
        self.fparam_dim = fparam_dim
        self.type_map = type_map
        self.output_dir = output_dir
        self._result: FittedRegressor | None = None
        self._trained_task: NeuralTask | None = None
        if strategy == "frozen_sklearn":
            return

        settings = {
            "property_name": property_name,
            "task_dim": task_dim,
            "intensive": intensive,
            "fitting_net_params": fitting_net_params,
            "learning_rate": learning_rate,
            "stop_lr": stop_lr,
            "decay_steps": decay_steps,
            "warmup_steps": warmup_steps,
            "max_steps": max_steps,
            "batch_size": batch_size,
            "save_freq": save_freq,
            "disp_freq": disp_freq,
        }
        if strategy == "mft":
            from dpa_adapt.mft import (
                MFTFineTuner,
            )

            self._joint = partial(
                MFTFineTuner,
                **settings,
                aux_branch=aux_branch,
                aux_prob=aux_prob,
                downstream_task_type=downstream_task_type,
                aux_batch_size=aux_batch_size,
                downstream_batch_size=downstream_batch_size,
            )
        else:
            from dpa_adapt.trainer import (
                DPATrainer,
            )

            self._single = partial(
                DPATrainer,
                **settings,
                freeze_backbone=strategy == "frozen_head",
                init_branch=model_branch if init_branch is None else init_branch,
                loss_function=loss_function,
            )

    @property
    def predictor(self) -> Pipeline | None:
        """Return the fitted scikit-learn pipeline, if available."""
        return self._result.predictor if self._result is not None else None

    def close(self) -> None:
        """Release the descriptor session without discarding the fitted estimator."""
        if self._result is not None:
            self._result.extractor.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def _training_inputs(self, elements: list[str] | None) -> dict:
        return {
            "pretrained": self.pretrained,
            "type_map": elements,
            "seed": self.seed,
            "fparam_dim": self.fparam_dim,
            "output_dir": self.output_dir,
        }

    def fit(
        self,
        train_data: str | list[str],
        valid_data: str | list[str] | None = None,
        type_map: list[str] | None = None,
        target_key: str | list[str] | None = None,
        labels: np.ndarray | None = None,
        fmt: str | None = None,
        aux_data: str | list[str] | None = None,
    ) -> str | None:
        """Train the model.

        *frozen_sklearn* (default): extract descriptors, fit sklearn head.
        *frozen_head* / *finetune*: run ``dp train``.
        *mft*: jointly train a downstream task and an auxiliary energy head.

        Parameters
        ----------
        train_data : str | list[str]
            Path(s) to deepmd/npy system directories.
        valid_data : str | list[str], optional
            Required for ``frozen_head`` and ``finetune``, optional for joint
            training, and ignored by ``frozen_sklearn``.
        type_map : list[str], optional
            Element symbols.  Auto-inferred from the checkpoint and data
            ``type_map.raw`` when not provided.
        target_key : str or list[str], optional
            (frozen_sklearn) Label key, e.g. ``"energy"``.
        labels : np.ndarray, optional
            Unnamed regressor labels. Supply these or ``target_key``. For unnamed
            labels, ``evaluate()`` reads the default ``property`` label.
        fmt : str, optional
            dpdata input format for the scikit-learn strategy.
        aux_data : str | list[str], optional
            (mft only) Auxiliary training system directories.  Required when
            ``strategy='mft'`` and must be absent otherwise.

        Returns
        -------
        str or None
            The numbered checkpoint path for single-task neural training, the
            output directory for joint training or None for a fitted regressor.
        """
        elements = self.type_map if type_map is None else type_map
        if self.strategy == "mft":
            if aux_data is None:
                raise ValueError(
                    "strategy='mft' requires aux_data for the energy task."
                )
            joint = self._joint(**self._training_inputs(elements))
            joint.fit(train_data, aux_data, valid_data=valid_data)
            self._trained_task = joint.downstream_task()
            self.type_map = joint.type_map
            return joint.output_dir
        if aux_data is not None:
            raise ValueError(
                f"aux_data requires strategy='mft', got {self.strategy!r}."
            )
        if self.strategy == "frozen_sklearn":
            result = FittedRegressor.fit(
                load_data(train_data, fmt=fmt),
                extractor=DescriptorExtractor(
                    self.pretrained, self.model_branch, self.pooling, elements
                ),
                predictor_type=self.predictor_type,
                seed=self.seed,
                fparam_dim=self.fparam_dim,
                target_key=target_key,
                labels=labels,
            )
            self.close()
            self._result = result
            self.type_map = elements
            return None

        trainer = self._single(
            **self._training_inputs(elements),
            train_systems=train_data,
            valid_systems=valid_data,
        )
        checkpoint = trainer.fit()
        self._trained_task = NeuralTask(checkpoint)
        self.type_map = trainer.type_map
        return checkpoint

    def _neural_task(self, fmt: str | None) -> NeuralTask:
        """Use the fitted task, or locate an existing run when opening a directory."""
        if fmt is not None:
            raise ValueError("Neural prediction requires DeePMD system directories.")
        if self._trained_task is not None:
            return self._trained_task
        if self.strategy == "mft":
            return self._joint(**self._training_inputs(self.type_map)).downstream_task()
        from dpa_adapt.training import (
            training_checkpoint,
        )

        return NeuralTask(training_checkpoint(self.output_dir))

    def _regressor(self) -> FittedRegressor:
        if self._result is None:
            raise RuntimeError("Called before fit(). Train the model with fit() first.")
        return self._result

    def predict(self, data: str | list[str], fmt: str | None = None) -> DotDict:
        """Return predictions with shape (n_frames, task_dim).

        Fixed-feature regression accepts unlabeled data and an optional
        dpdata format. Neural prediction requires labels for the selected
        task and also returns labels, errors and frame and system counts.
        For joint energy training use ``evaluate()``.
        """
        if self.strategy == "frozen_sklearn":
            return self._regressor().predict(load_data(data, fmt=fmt))
        return self._neural_task(fmt).predict(data)

    def evaluate(self, data: str | list[str], fmt: str | None = None) -> DotDict:
        """Return predictions, labels, MAE, RMSE and R² for labeled systems.

        Each metric is a float for a single label name, including a vector-valued
        label. For a list of names, each metric is a dictionary keyed by label
        name. Only the scikit-learn strategy accepts a dpdata format.
        """
        if self.strategy == "frozen_sklearn":
            return self._regressor().evaluate(load_data(data, fmt=fmt))
        return self._neural_task(fmt).evaluate(data)

    def freeze(self, output_path: str | os.PathLike[str] | None = None) -> str:
        """Save a predictor bundle or export the fitted DeePMD task.

        Parameters
        ----------
        output_path : str or path-like, optional
            Path to the scikit-learn bundle (default ``frozen_model.pth``) or
            exported DeePMD model (default ``frozen_model.pte``; bare and
            numbered prefixes also default to ``.pte``).

        Returns
        -------
        str
            Path to the saved file.
        """
        if self.strategy == "frozen_sklearn":
            return self._regressor().save(
                os.fspath(output_path) if output_path else "frozen_model.pth"
            )
        if self._trained_task is None:
            raise RuntimeError(
                "freeze() was called before fit(). Train the model with fit() first."
            )

        from deepmd.export import (
            with_default_suffix,
        )
        from deepmd.export.checkpoint import (
            export_checkpoint,
        )

        target = os.fspath(output_path) if output_path else "frozen_model"
        path = Path(with_default_suffix(target, ".pte")).absolute()
        if path.suffix not in {".pte", ".pt2"}:
            raise ValueError("Use a .pte or .pt2 output path for a DeePMD model.")
        path.parent.mkdir(parents=True, exist_ok=True)
        export_checkpoint(
            self._trained_task.checkpoint,
            output=str(path),
            head=self._trained_task.head,
        )
        return str(path)
