# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Mapping,
)

import array_api_compat

from deepmd.data.fields import (
    DataRequirementItem,
    SampledFrameTransform,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
)
from deepmd.utils.plugin import (
    PluginRegistry,
)


def prefactor(start: float, limit: float, ratio: float) -> float:
    """Interpolate along the learning-rate schedule without scaling fixed weights."""
    return start if start == limit else limit + (start - limit) * ratio


class Loss(ABC, PluginRegistry, registry="loss"):
    r"""Base interface for objectives :math:`L(\hat y,y)`.

    Concrete losses map model outputs and labels to a scalar objective and
    return diagnostic metrics alongside it.
    """

    @abstractmethod
    def __call__(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        """Compute the scalar objective and training diagnostics.

        Returns
        -------
        loss : Array
            The scalar loss to minimize.
        more_loss : dict[str, Array]
            Additional loss terms/metrics for logging.
        """

    @property
    @abstractmethod
    def training_metrics(self) -> Mapping[str, Diagnostic]:
        """Declare the default display columns, their labels and sampling units."""

    @property
    def training_metric_names(self) -> tuple[str, ...]:
        """Return the configured display columns without evaluating a batch."""
        return tuple(self.training_metrics)

    @property
    def metric_labels(self) -> Mapping[str, tuple[str, ...]]:
        """Return optional label dependencies for training-step averages."""
        return {
            name: metric.labels
            for name, metric in self.training_metrics.items()
            if metric.labels
        }

    @property
    @abstractmethod
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""

    def frame_transform(
        self, type_map: list[str], stream: str = "default"
    ) -> SampledFrameTransform | None:
        """Return a per-frame data transform this objective needs, or None.

        The trainer installs the transform on each dataset of the task.
        It constructs or projects labels before frames are batched.

        Parameters
        ----------
        type_map : list[str]
            Element names of the model, which a transform needs in order to map
            elements onto types.
        stream : str
            Which dataset the transform is for. An objective whose randomness
            must not be shared between datasets derives its draw sequence from
            this, so the caller passes something stable and distinct per
            dataset. The trainer uses ``<task>/training`` and
            ``<task>/validation``.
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
