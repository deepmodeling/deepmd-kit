# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import array_api_compat

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.loss.loss import (
    Loss,
)
from deepmd.dpmodel.loss.reduction import (
    has_labels,
    label_frames,
    tensor_mse,
)
from deepmd.utils.version import (
    check_version_compatibility,
)


class TensorLoss(Loss):
    r"""Loss on local and global tensors (e.g. dipole, polarizability).

    With atomic tensors :math:`T_i`, global tensor :math:`T`, and optional
    atomic scalar weights :math:`a_i`, the objective is

    .. math::

       L=p_{\mathrm{atom}}\left\langle
       [a_i(T_i-\hat T_i)]^2\right\rangle
       +p_{\mathrm{global}}\left\langle(T-\hat T)^2\right\rangle.

    Padded atoms are omitted from the local mean.  Reported global RMSE is
    divided by the number of real atoms, matching the convention for
    extensive tensor labels.

    Parameters
    ----------
    tensor_name : str
        The name of the tensor in model predictions.
    tensor_size : int
        The size (dimension) of the tensor.
    label_name : str
        The name of the tensor in labels.
    pref_atomic : float
        The prefactor of the weight of atomic (local) loss.
    pref : float
        The prefactor of the weight of global loss.
    enable_atomic_weight : bool
        If true, atomic weight will be used in the loss calculation.
    **kwargs
        Other keyword arguments.
    """

    def __init__(
        self,
        tensor_name: str,
        tensor_size: int,
        label_name: str,
        pref_atomic: float = 0.0,
        pref: float = 0.0,
        enable_atomic_weight: bool = False,
        **kwargs: Any,
    ) -> None:
        self.tensor_name = tensor_name
        self.tensor_size = tensor_size
        self.label_name = label_name
        self.local_weight = pref_atomic
        self.global_weight = pref
        self.enable_atomic_weight = enable_atomic_weight

        assert self.local_weight >= 0.0 and self.global_weight >= 0.0, (
            "Can not assign negative weight to `pref` and `pref_atomic`"
        )
        self.has_local_weight = self.local_weight > 0.0
        self.has_global_weight = self.global_weight > 0.0
        assert self.has_local_weight or self.has_global_weight, (
            "Can not assign zero weight both to `pref` and `pref_atomic`"
        )

    def call(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        r"""Evaluate the weighted local and global tensor MSE.

        This applies the objective in :class:`TensorLoss`, including optional
        per-atom weights and padding masks.
        """
        del learning_rate, mae
        loss = 0
        more_loss = {}
        for atomic, weight in ((True, self.local_weight), (False, self.global_weight)):
            if not weight:
                continue
            pred_key = self.tensor_name if atomic else "global_" + self.tensor_name
            key = "atom_" + self.label_name if atomic else self.label_name
            if pred_key not in model_dict or key not in label_dict:
                continue
            frames = label_frames(label_dict, key)
            mse, rmse = tensor_mse(
                model_dict[pred_key],
                label_dict[key],
                self.tensor_size,
                natoms,
                model_dict.get("mask"),
                frames,
                atomic=atomic,
                weights=(
                    label_dict["atom_weight"]
                    if atomic and self.enable_atomic_weight
                    else None
                ),
            )
            loss += weight * mse
            scope = "local" if atomic else "global"
            more_loss[f"rmse_{scope}_{self.tensor_name}"] = self.display_if_exist(
                rmse, has_labels(frames)
            )
        xp = array_api_compat.array_namespace(next(iter(model_dict.values())))
        more_loss["rmse"] = xp.sqrt(loss)
        return loss, more_loss

    @property
    def training_metric_names(self) -> tuple[str, ...]:
        """Return configured local and global tensor metrics."""
        names = tuple(
            f"rmse_{scope}_{self.tensor_name}"
            for scope, enabled in (
                ("local", self.has_local_weight),
                ("global", self.has_global_weight),
            )
            if enabled
        )
        return ("rmse", *names)

    @property
    def metric_labels(self) -> dict[str, tuple[str, ...]]:
        """Resolve the local and global labels for the configured tensor."""
        labels = {}
        if self.has_local_weight:
            labels[f"rmse_local_{self.tensor_name}"] = ("atom_" + self.label_name,)
        if self.has_global_weight:
            labels[f"rmse_global_{self.tensor_name}"] = (self.label_name,)
        return labels

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        label_requirement = []
        if self.has_local_weight:
            label_requirement.append(
                DataRequirementItem(
                    "atomic_" + self.label_name,
                    ndof=self.tensor_size,
                    atomic=True,
                    must=False,
                    high_prec=False,
                )
            )
        if self.has_global_weight:
            label_requirement.append(
                DataRequirementItem(
                    self.label_name,
                    ndof=self.tensor_size,
                    atomic=False,
                    must=False,
                    high_prec=False,
                )
            )
        if self.enable_atomic_weight:
            label_requirement.append(
                DataRequirementItem(
                    "atomic_weight",
                    ndof=1,
                    atomic=True,
                    must=False,
                    high_prec=False,
                    default=1.0,
                    source_policy="default",
                )
            )
        return label_requirement

    def serialize(self) -> dict:
        """Serialize the loss module."""
        return {
            "@class": "TensorLoss",
            "@version": 1,
            "tensor_name": self.tensor_name,
            "tensor_size": self.tensor_size,
            "label_name": self.label_name,
            "pref_atomic": self.local_weight,
            "pref": self.global_weight,
            "enable_atomic_weight": self.enable_atomic_weight,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "TensorLoss":
        """Deserialize the loss module."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        return cls(**data)
