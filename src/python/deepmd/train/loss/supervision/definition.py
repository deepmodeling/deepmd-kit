# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Iterable,
    Mapping,
)
from typing import (
    Any,
    Self,
)

import array_api_compat

from deepmd.atomistic.quantities import (
    ModelOutputs,
    ObservedValues,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
    SampledFrameTransform,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_output_kind,
)
from deepmd.dpmodel.definition.registry import (
    PluginRegistry,
)
from deepmd.metrics.errors import (
    comparable,
)
from deepmd.tensors.array_api import (
    Array,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
    Diagnostic,
)
from deepmd.train.options.loss import (
    check_loss_weight,
)


class LossInputs(dict[str, Array]):
    """Aligned prediction tensors with the physical domains of the evaluation."""

    def __init__(self, outputs: ModelOutputs, atom_types: Array) -> None:
        super().__init__(outputs)
        self.outputs = outputs
        self.atom_types = atom_types

    def observed(self, name: str, target: Array, frames: Array | bool) -> Array:
        """Select observed frames or rows in the named output's physical domain."""
        return comparable(self.outputs, name, ObservedValues(target), frames)


def check_schedule(
    starter_learning_rate: float, weights: Iterable[tuple[float, float]]
) -> None:
    """Validate both endpoints before interpolating a loss schedule."""
    if not 0 < starter_learning_rate < math.inf:
        raise ValueError("starter_learning_rate must be finite and positive.")
    active = False
    for start, limit in weights:
        check_loss_weight(start)
        check_loss_weight(limit)
        active = active or start > 0 or limit > 0
    if not active:
        raise ValueError("A loss schedule requires at least one active term.")


def prefactor(start: float, limit: float, ratio: float) -> float:
    """Interpolate along the learning-rate schedule without scaling fixed weights."""
    return start if start == limit else start * ratio + limit * (1.0 - ratio)


class Loss(ABC, PluginRegistry, registry="loss"):
    r"""Base interface for objectives :math:`L(\hat y,y)`.

    Concrete losses map model outputs and labels to a scalar objective and
    return diagnostic metrics alongside it.
    """

    # None requests all model outputs and leaves the curvature method unset.
    required_outputs: frozenset[str] | None = None
    hessian_method: str | None = None
    output_kind: str | None = None

    @classmethod
    def _check_output_kind(cls, model: Any) -> None:
        """Reject same-named fields from a different physical readout."""
        if cls.output_kind is None:
            return
        kind = model_output_kind(model)
        if kind != cls.output_kind:
            raise ValueError(
                f"{cls.__name__} requires output kind {cls.output_kind!r}, got {kind!r}."
            )

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> "Loss":
        """Bind normalized objective settings to a model and reference rate.

        Objectives that need model metadata or a learning-rate schedule
        supply those constructor arguments here.
        """
        return cls(**params)

    @abstractmethod
    def __call__(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
        *,
        supervised_positions: dict[str, Array | bool] | None = None,
        report: BatchMetrics | None = None,
    ) -> tuple[Array, dict[str, Array]]:
        """Compute the scalar objective and training diagnostics.

        For spin models, ``model_dict["spin"]`` carries the input condition.
        The predicted magnetic force and its site mask are ``force_mag`` and
        ``mask_mag``, respectively.

        When requested, ``supervised_positions`` receives the union of the
        observed positions using each prediction. Frame outputs follow the
        frame axis and site outputs follow the input atom or point layout.
        Scalar booleans represent homogeneous selections. Loss weights and
        the numerical values of the residuals do not determine participation.
        An optional ``report`` records detached totals and observation counts
        for callers pooling diagnostics across batches.

        Returns
        -------
        loss : Array
            The scalar loss to minimize.
        metrics : dict[str, Array]
            Additional loss terms/metrics for logging.
        """

    @property
    @abstractmethod
    def training_metrics(self) -> Mapping[str, Diagnostic]:
        """Declare the default display columns, their labels and sampling units."""

    @property
    @abstractmethod
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""

    def finish_validation(self, metrics: dict[str, tuple[float, float]]) -> None:
        """Combine terms with independent denominators after pooling all batches."""

    def validate_batch(self, batch: dict[str, Any]) -> None:
        """Check objective-specific constraints on the normalized host batch."""

    def frame_transform(
        self, type_map: list[str], stream: str = "default", *, validation: bool = False
    ) -> SampledFrameTransform | None:
        """Return a per-frame data transform this objective needs, or None.

        The trainer installs the transform on each dataset of the task.
        It constructs or projects labels before frames are batched.

        Parameters
        ----------
        type_map : list[str]
            Element names in model type order.
        stream : str
            Stable identifier for the dataset's random stream. The trainer
            uses ``<task>/training`` and ``<task>/validation``.
        validation : bool
            Whether to bind the transform for validation. A transform may
            use a fixed probe per frame on this split.
        """
        return None

    @property
    def supports_ragged_batches(self) -> bool:
        """Whether this objective accepts a flat per-node batch axis."""
        return False

    @staticmethod
    def display_if_exist(loss: Array, find_property: Array | bool) -> Array:
        """Return NaN if no frame carries the labels for this diagnostic."""
        xp = array_api_compat.array_namespace(loss)
        if isinstance(find_property, (int, float)):
            return loss if find_property else xp.full_like(loss, xp.nan)
        # The availability flag is already on the device. A host scalar
        # transfer for each diagnostic would synchronize the training stream.
        return xp.where(
            xp.astype(find_property, xp.bool, copy=False),
            loss,
            xp.full_like(loss, xp.nan),
        )


class ScheduledLoss(Loss):
    """An objective with term weights scheduled by the learning rate."""

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> Self:
        """Use the training schedule's reference rate for weight interpolation."""
        cls._check_output_kind(model)
        params["starter_learning_rate"] = start_lr
        return cls(**params)


def build_loss(loss_params: Mapping[str, Any], model: Any, start_lr: float) -> Loss:
    """Bind one objective to its output dimensions and reduction convention.

    Parameters
    ----------
    loss_params : Mapping[str, Any]
        Normalized settings for this task's objective.
    model
        Model supplying the physical output names and dimensions.
    start_lr : float
        Reference rate for objectives with scheduled weights.
    """
    # Importing the built-in objectives registers them with Loss.
    from deepmd.train.loss.potential.energy import (  # noqa: F401
        EnergyLoss,
    )
    from deepmd.train.loss.potential.spin import (  # noqa: F401
        EnergySpinLoss,
    )
    from deepmd.train.loss.properties.frame import (  # noqa: F401
        PropertyLoss,
    )
    from deepmd.train.loss.properties.grid_density import (  # noqa: F401
        GridDensityLoss,
    )
    from deepmd.train.loss.properties.population import (  # noqa: F401
        PopulationLoss,
    )
    from deepmd.train.loss.properties.tensor import (  # noqa: F401
        DOSLoss,
        TensorLoss,
    )
    from deepmd.train.loss.unimol.pretraining import (  # noqa: F401
        UniMolLoss,
    )

    params = dict(loss_params)
    kind = params.pop("type", "ener")
    objective = Loss.find_class_by_type(kind)
    if objective is None:
        raise ValueError(f"Unsupported loss type: {kind}")
    return objective.from_config(model, start_lr, **params)
