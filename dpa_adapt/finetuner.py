# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt a DPA descriptor with a scikit-learn regressor or a DeePMD fitting head."""

import logging
import os
from pathlib import (
    Path,
)
from typing import (
    Any,
    ClassVar,
)

import dpdata
import numpy as np

from deepmd.pretrained.registry import (
    resolve_model_source,
)
from dpa_adapt._validation import (
    validate_fparam_dim,
    validate_pooling,
    validate_predictor_path,
)
from dpa_adapt.conditions import (
    ConditionManager,
)
from dpa_adapt.data.loader import (
    load_data,
    load_labels,
)
from dpa_adapt.descriptors import (
    DescriptorExtractor,
    frame_parameters,
)
from dpa_adapt.evaluation import (
    evaluate_regressor,
    r2_score,
)
from dpa_adapt.utils.dotdict import (
    DotDict,
)

_LOG = logging.getLogger("dpa_adapt")


class DPAFineTuner:
    """Adapt a pretrained DPA model to a downstream property via transfer learning.

    Four strategies, selected by *strategy*.

    ====================  =====================================================
    ``frozen_sklearn``    (default, CPU) Freeze the DPA backbone, extract
                          descriptors once, pool, and fit a scikit-learn
                          regressor (Ridge, random forest, or MLP).
    ``frozen_head``      Freeze the backbone, train only a neural property
                          fitting net via ``dp train``.
    ``finetune``          Fine-tune the full network (descriptor + fitting
                          net) end-to-end via ``dp train``.
    ``mft``               Multi-task fine-tuning: a downstream property head
                          is trained jointly with an auxiliary force/energy
                          head to regularise the representation.  Requires
                          *aux_data* at ``fit()`` time.
    ====================  =====================================================

    Parameters
    ----------
    pretrained : str
        Path to the pretrained DPA checkpoint (``.pt``).
    model_branch : str or None
        Multi-task branch for descriptor extraction or single-task adaptation.
    predictor : str
        (frozen_sklearn only) scikit-learn head: ``"rf"``, ``"linear"`` /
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
        Label key written under ``set.*/`` (e.g. ``"bandgap"``).  Used by
        all non-``frozen_sklearn`` strategies, and by ``frozen_sklearn``
        when *target_key* is not passed explicitly to ``fit()``.
    task_dim : int
        Output dimensionality of the property fitting net.
    intensive : bool
        If True (default), the property is intensive and frame-averaged;
        if False it is extensive (summed).
    init_branch : str or None
        Override ``model_branch`` for single-task adaptation.
    learning_rate, stop_lr : float
        Start and end points of the exponential learning-rate schedule
        (training paradigms).
    decay_steps : int or None
        Steps between LR decays for the ``exp`` scheduler (DeePMD-kit
        native).  ``None`` (default) auto-selects: 1000 for
        ``frozen_head``/``finetune``; 1000 for MFT property mode,
        5000 for MFT ener mode.
    warmup_steps : int
        Linear LR warmup steps (deepmd-kit native).  0 = disabled.
    max_steps : int
        Total training steps (LP / FT / MFT).
    batch_size : str or int
        DeePMD-kit batch-size spec (e.g. ``"auto:512"`` or 128).
    loss_function : str
        ``"mse"`` or ``"smooth_mae"`` (training paradigms).
    fitting_net_params : dict or None
        Extra kwargs merged into the fitting-net config (e.g.
        ``{"neuron": [128, 128]}``).  Applies to ``frozen_head``,
        ``finetune``, and ``mft`` strategies.
    fparam_dim : int
        Dimension of per-frame context features (e.g. temperature,
        humidity).  When > 0, ``set.*/fparam.npy`` of shape
        ``(n_frames, fparam_dim)`` is read automatically for all
        strategies.  For ``frozen_sklearn``, fparam columns are
        standardized and concatenated to the descriptor via
        ``ConditionManager``. For an MFT energy task, a positive value must
        match the pretrained energy head's ``numb_fparam``. Default 0.
    output_dir : str
        Directory for ``input.json``, checkpoints, and logs.
    save_freq, disp_freq : int
        Checkpoint save and log-display intervals (steps).

    aux_branch : str
        (MFT only) Pre-trained branch for the auxiliary force/energy head.
    aux_prob : float
        (MFT only) Sampling weight of the auxiliary task.
    type_map : list[str] or None
        Element symbols. Joint training requires a map that covers both datasets.
        Auto-detected from the checkpoint if not provided.
    downstream_task_type : str
        (MFT only) Task type of the downstream head (``"property"`` etc.).
    aux_batch_size : str or int or None
        (MFT only) Batch-size spec for the auxiliary head.
    downstream_batch_size : str or int or None
        (MFT only) Batch-size spec for the downstream head.
    """

    _VALID_STRATEGIES: ClassVar[set[str]] = {
        "frozen_sklearn",
        "frozen_head",
        "finetune",
        "mft",
    }

    def __init__(
        self,
        pretrained: str,
        model_branch: str | None = None,
        predictor: str = "rf",
        pooling: str = "mean",
        seed: int = 42,
        # ---- training paradigms ----
        strategy: str = "frozen_sklearn",
        property_name: str = "property",
        task_dim: int = 1,
        intensive: bool = True,
        init_branch: str | None = None,
        learning_rate: float = 1e-3,
        stop_lr: float = 1e-5,
        decay_steps: int
        | None = None,  # None → auto: 1000 for training, MFT auto-detect
        warmup_steps: int = 0,
        max_steps: int = 100_000,
        batch_size: str | int = "auto:512",
        loss_function: str = "mse",
        fitting_net_params: dict | None = None,
        fparam_dim: int = 0,
        output_dir: str = "./dpa_output",
        save_freq: int = 10_000,
        disp_freq: int = 1_000,
        # ---- mft-only ----
        aux_branch: str = "Default",
        aux_prob: float = 0.5,
        type_map: list[str] | None = None,
        downstream_task_type: str = "property",
        aux_batch_size: str | int | None = None,
        downstream_batch_size: str | int | None = None,
    ) -> None:
        validate_pooling(pooling)
        if strategy not in self._VALID_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {sorted(self._VALID_STRATEGIES)}; "
                f"got {strategy!r}"
            )
        validate_fparam_dim(fparam_dim)

        self.strategy = strategy

        self.pretrained = resolve_model_source(os.fspath(pretrained))
        self.model_branch = model_branch
        self.predictor_type = predictor
        self.pooling = pooling
        self.seed = seed

        # Training-paradigm params (unused by frozen_sklearn).
        self.property_name = property_name
        self.task_dim = task_dim
        self.intensive = intensive
        self.init_branch = init_branch if init_branch is not None else model_branch
        self.learning_rate = learning_rate
        self.stop_lr = stop_lr
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.loss_function = loss_function
        self.fitting_net_params = fitting_net_params
        self.fparam_dim = fparam_dim
        self.output_dir = output_dir
        self.save_freq = save_freq
        self.disp_freq = disp_freq

        # MFT-only parameters.
        self.aux_branch = aux_branch
        self.aux_prob = aux_prob
        self.type_map = type_map
        self.downstream_task_type = downstream_task_type
        self.aux_batch_size = aux_batch_size
        self.downstream_batch_size = downstream_batch_size

        if strategy == "mft":
            if not 0.0 <= float(aux_prob) <= 1.0:
                raise ValueError(
                    f"aux_prob must be in [0, 1] when strategy='mft'; got {aux_prob!r}."
                )
            if not isinstance(property_name, str) or not property_name.isidentifier():
                raise ValueError(
                    "property_name is required when strategy='mft' and must be a "
                    f"valid Python identifier; got {property_name!r}."
                )

        self._mft = None
        if self.type_map is None:
            self.type_map = []
        self._target_key = None
        self._task_dim = 1
        self.predictor = None  # sklearn object after fit()
        self._fitted = False
        self._extractor: DescriptorExtractor | None = None
        self._condition_manager = None

    def _fit_training(
        self,
        train_data: str | list[str],
        valid_data: str | list[str] | None,
        type_map: list[str] | None,
    ) -> str:
        """Delegate to DPATrainer for single-task ``dp train``."""
        from dpa_adapt.trainer import (
            DPATrainer,
        )

        freeze = self.strategy == "frozen_head"
        trainer = DPATrainer(
            pretrained=self.pretrained,
            init_branch=self.init_branch,
            freeze_backbone=freeze,
            property_name=self.property_name,
            task_dim=self.task_dim,
            intensive=self.intensive,
            train_systems=train_data,
            valid_systems=valid_data,
            type_map=type_map,
            fitting_net_params=self.fitting_net_params,
            learning_rate=self.learning_rate,
            stop_lr=self.stop_lr,
            decay_steps=self.decay_steps if self.decay_steps is not None else 1000,
            warmup_steps=self.warmup_steps,
            max_steps=self.max_steps,
            batch_size=self.batch_size,
            loss_function=self.loss_function,
            fparam_dim=self.fparam_dim,
            seed=self.seed,
            output_dir=self.output_dir,
            save_freq=self.save_freq,
            disp_freq=self.disp_freq,
        )
        ckpt_path = trainer.fit()
        self.type_map = trainer.type_map or []
        self._fitted = True
        return ckpt_path

    def _run_training_predict(
        self, data: str | list[str], fmt: str | None = None
    ) -> DotDict:
        """Evaluate a single-task property checkpoint on DeePMD systems."""
        from dpa_adapt.evaluation import (
            evaluate_checkpoint,
            expand_systems,
            training_checkpoint,
        )

        if fmt is not None:
            raise ValueError(
                "fmt is not supported for frozen_head/finetune predict(). "
                "Provide deepmd/npy system directories."
            )
        return evaluate_checkpoint(
            training_checkpoint(self.output_dir), expand_systems(data, "data")
        )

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
        *mft*: multi-task fine-tuning (property head + force-field head).

        Parameters
        ----------
        train_data : str | list[str]
            Path(s) to deepmd/npy system directories.
        valid_data : str | list[str], optional
            Validation system directories.  Required for training paradigms;
            ignored by ``frozen_sklearn``.
        type_map : list[str], optional
            Element symbols.  Auto-inferred from the checkpoint and data
            ``type_map.raw`` when not provided.
        target_key : str, optional
            (frozen_sklearn) Label key, e.g. ``"energy"``.
        labels : np.ndarray, optional
            (frozen_sklearn) Pre-computed labels.
        fmt : str, optional
            dpdata input format for the scikit-learn strategy.
        aux_data : str | list[str], optional
            (mft only) Auxiliary training system directories.  Required when
            ``strategy='mft'``; must be absent otherwise.
        """
        if self.strategy == "frozen_sklearn":
            return self._fit_sklearn(train_data, type_map, target_key, labels, fmt)

        if self.strategy == "mft":
            if aux_data is None:
                raise ValueError(
                    "strategy='mft' requires aux_data. "
                    "Provide auxiliary system directories for the force-field head."
                )
            if type_map is not None:
                self.type_map = type_map
                if self._mft is not None:
                    self._mft.type_map = type_map
            return self._fit_mft(train_data, aux_data, valid_data)

        # ---- single-task training paradigms ----
        if aux_data is not None:
            raise ValueError(
                f"aux_data is only valid when strategy='mft'; "
                f"got strategy={self.strategy!r}."
            )

        if type_map is None:
            type_map = self.type_map or None
        return self._fit_training(train_data, valid_data, type_map)

    def _fit_mft(
        self,
        train_data: str | list[str],
        aux_data: str | list[str],
        valid_data: str | list[str] | None = None,
    ) -> str:
        """Delegate to MFTFineTuner for multi-task fine-tuning."""
        mft = self._ensure_mft()
        mft.fit(train_data=train_data, aux_data=aux_data, valid_data=valid_data)
        self._fitted = True
        return self.output_dir

    def _ensure_mft(self) -> Any:
        """Create the MFT delegate on first use."""
        from dpa_adapt.mft import (
            MFTFineTuner,
        )

        if self._mft is None:
            self._mft = MFTFineTuner(
                pretrained=self.pretrained,
                aux_branch=self.aux_branch,
                aux_prob=self.aux_prob,
                type_map=self.type_map or None,
                fitting_net_params=self.fitting_net_params,
                downstream_task_type=self.downstream_task_type,
                property_name=self.property_name,
                task_dim=self.task_dim,
                intensive=self.intensive,
                learning_rate=self.learning_rate,
                stop_lr=self.stop_lr,
                decay_steps=self.decay_steps,
                warmup_steps=self.warmup_steps,
                max_steps=self.max_steps,
                batch_size=self.batch_size,
                aux_batch_size=self.aux_batch_size,
                downstream_batch_size=self.downstream_batch_size,
                seed=self.seed,
                fparam_dim=self.fparam_dim,
                output_dir=self.output_dir,
                save_freq=self.save_freq,
                disp_freq=self.disp_freq,
            )
        return self._mft

    def _fit_sklearn(
        self,
        data: str | list[str],
        type_map: list[str] | None = None,
        target_key: str | list[str] | None = None,
        labels: np.ndarray | None = None,
        fmt: str | None = None,
    ) -> None:
        """Fit a scikit-learn regressor on pooled and conditioned features."""
        if target_key is not None and labels is not None:
            raise ValueError(
                "target_key and labels are mutually exclusive; provide only one."
            )
        if target_key is None and labels is None:
            raise ValueError("Either target_key or labels must be provided.")

        self.type_map = type_map or self.type_map
        self._target_key = target_key if target_key is not None else "property"

        systems = load_data(data, fmt=fmt)
        if self._extractor is not None:
            self._extractor.close()
        self._extractor = DescriptorExtractor(
            self.pretrained, self.model_branch, self.pooling, self.type_map
        )
        features = self._extractor.extract(systems)
        self._condition_manager = None
        if self.fparam_dim > 0:
            conditions = frame_parameters(systems, self.fparam_dim)
            self._condition_manager = ConditionManager()
            context = self._condition_manager.fit_transform(conditions)
            features = np.concatenate([features, context], axis=1)

        if labels is not None:
            y = np.asarray(labels)
        else:
            y = load_labels(systems, self._target_key)

        self._task_dim = 1 if y.ndim == 1 else y.shape[-1]
        y_flat = y.ravel() if self._task_dim == 1 else y

        from dpa_adapt.utils.sklearn_heads import (
            build_regressor,
        )

        self.predictor = build_regressor(self.predictor_type, self.seed, self._task_dim)
        self.predictor.fit(features, y_flat)
        self._fitted = True

    def predict(self, data: str | list[str], fmt: str | None = None) -> DotDict:
        """
        Predict with the adapted model.

        ``frozen_sklearn`` extracts features and runs the fitted sklearn
        predictor. Training strategies evaluate the selected property head
        directly on the training checkpoint.

        Parameters
        ----------
        data : str | list[str]
            Path(s) to deepmd/npy system directories.
        fmt : str, optional
            dpdata input format for the scikit-learn strategy.

        Returns
        -------
        DotDict
            ``predictions`` : np.ndarray, shape (n_frames, task_dim)
        """
        if self.strategy in {"frozen_head", "finetune"}:
            return self._run_training_predict(data, fmt=fmt)
        if self.strategy == "mft":
            if fmt is not None:
                raise ValueError(
                    "fmt is not supported for mft predict(); "
                    "provide deepmd/npy system directories."
                )
            return self._ensure_mft().predict(data)

        predictions, _ = self._predict_sklearn(data, fmt)
        return DotDict(predictions=predictions)

    def _predict_sklearn(
        self, data: str | list[str], fmt: str | None
    ) -> tuple[np.ndarray, list[dpdata.System]]:
        """Retain the input systems so evaluation reads labels from the same frames."""
        if not self._fitted or self._extractor is None:
            raise RuntimeError(
                "predict() was called before fit(). Train the model with fit() first."
            )
        systems = load_data(data, fmt=fmt)
        features = self._extractor.transform(
            systems, self._condition_manager, self.fparam_dim
        )
        raw = self.predictor.predict(features)
        predictions = np.asarray(raw).reshape(-1, self._task_dim)
        return predictions, systems

    def evaluate(self, data: str | list[str], fmt: str | None = None) -> DotDict:
        """
        Predict on ``data`` and compute evaluation metrics against stored labels.

        Parameters
        ----------
        data : str | list[str]
            Path(s) to deepmd/npy system directories with label files.
        fmt : str, optional
            dpdata input format for the scikit-learn strategy.

        Returns
        -------
        DotDict
            mae, rmse, r2 : float
            predictions   : np.ndarray, shape (n_frames, task_dim)
            labels        : np.ndarray, shape (n_frames, task_dim)
        """
        if self.strategy == "frozen_sklearn":
            predictions, systems = self._predict_sklearn(data, fmt)
            labels = load_labels(systems, self._target_key)
            return evaluate_regressor(predictions, labels, self._target_key)

        if self.strategy == "mft":
            if fmt is not None:
                raise ValueError(
                    "fmt is not supported for mft evaluate(). "
                    "Provide deepmd/npy system directories."
                )
            result = self._ensure_mft().evaluate(data)
        else:
            result = self.predict(data, fmt=fmt)

        result.r2 = r2_score(result.predictions, result.labels)
        return result

    def freeze(self, output_path: str | None = None) -> str:
        """Save a predictor bundle or export the fitted DeePMD task.

        Parameters
        ----------
        output_path : str, optional
            Path to the scikit-learn bundle (default ``frozen_model.pth``) or
            exported DeePMD model (default ``frozen_model.pte``).

        Returns
        -------
        str
            Path to the saved file.
        """
        if not self._fitted:
            raise RuntimeError(
                "freeze() was called before fit(). Train the model with fit() first."
            )

        if self.strategy != "frozen_sklearn":
            from deepmd.export.checkpoint import (
                export_checkpoint,
            )
            from dpa_adapt.evaluation import (
                training_checkpoint,
            )

            path = Path(output_path or "frozen_model.pte").absolute()
            if path.suffix not in {".pte", ".pt2"}:
                raise ValueError("Use a .pte or .pt2 output path for a DeePMD model.")
            path.parent.mkdir(parents=True, exist_ok=True)
            if self.strategy == "mft":
                mft = self._ensure_mft()
                checkpoint, head = mft.checkpoint(), mft.downstream_head
            else:
                checkpoint, head = training_checkpoint(self.output_dir), None
            export_checkpoint(checkpoint, output=str(path), head=head)
            return str(path)

        if self.predictor is None:
            raise RuntimeError(
                "freeze() expected a fitted sklearn predictor, but none was found."
            )

        bundle = {
            "format_version": 1,
            "pretrained": self.pretrained,
            "model_branch": self.model_branch,
            "predictor": self.predictor,
            "target_key": self._target_key,
            "type_map": self.type_map,
            "task_dim": self._task_dim,
            "predictor_type": self.predictor_type,
            "pooling": self.pooling,
            "condition_manager": self._condition_manager,
            "fparam_dim": self.fparam_dim,
        }

        output_path = str(output_path or "frozen_model.pth")
        validate_predictor_path(output_path)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        import torch

        torch.save(bundle, output_path)
        _LOG.info("Predictor bundle saved to %s", output_path)
        return output_path
