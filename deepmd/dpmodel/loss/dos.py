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


class DOSLoss(Loss):
    r"""Loss on DOS (density of states) for both local and global predictions.

    For DOS bin :math:`k`, define its discrete cumulative distribution by

    .. math::

       C_k=\sum_{q=0}^{k}D_q.

    The optimized objective combines global and atomic DOS and CDF errors,

    .. math::

       L=p_D\langle(D-\hat D)^2\rangle
       +p_C\langle(C-\hat C)^2\rangle
       +p_{D_i}\langle(D_i-\hat D_i)^2\rangle
       +p_{C_i}\langle(C_i-\hat C_i)^2\rangle.

    Padded atoms are excluded from the atomic averages.  Each prefactor uses
    :math:`p=p_{\mathrm{limit}}+(p_{\mathrm{start}}-p_{\mathrm{limit}})
    \eta/\eta_0`.

    Parameters
    ----------
    starter_learning_rate : float
        The learning rate at the start of the training.
    numb_dos : int
        The number of DOS components.
    start_pref_dos : float
        The prefactor of global DOS loss at the start of the training.
    limit_pref_dos : float
        The prefactor of global DOS loss at the end of the training.
    start_pref_cdf : float
        The prefactor of global CDF loss at the start of the training.
    limit_pref_cdf : float
        The prefactor of global CDF loss at the end of the training.
    start_pref_ados : float
        The prefactor of atomic DOS loss at the start of the training.
    limit_pref_ados : float
        The prefactor of atomic DOS loss at the end of the training.
    start_pref_acdf : float
        The prefactor of atomic CDF loss at the start of the training.
    limit_pref_acdf : float
        The prefactor of atomic CDF loss at the end of the training.
    **kwargs
        Other keyword arguments.
    """

    def __init__(
        self,
        starter_learning_rate: float,
        numb_dos: int,
        start_pref_dos: float = 1.00,
        limit_pref_dos: float = 1.00,
        start_pref_cdf: float = 1000,
        limit_pref_cdf: float = 1.00,
        start_pref_ados: float = 0.0,
        limit_pref_ados: float = 0.0,
        start_pref_acdf: float = 0.0,
        limit_pref_acdf: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.starter_learning_rate = starter_learning_rate
        self.numb_dos = numb_dos
        self.start_pref_dos = start_pref_dos
        self.limit_pref_dos = limit_pref_dos
        self.start_pref_cdf = start_pref_cdf
        self.limit_pref_cdf = limit_pref_cdf
        self.start_pref_ados = start_pref_ados
        self.limit_pref_ados = limit_pref_ados
        self.start_pref_acdf = start_pref_acdf
        self.limit_pref_acdf = limit_pref_acdf

        assert (
            self.start_pref_dos >= 0.0
            and self.limit_pref_dos >= 0.0
            and self.start_pref_cdf >= 0.0
            and self.limit_pref_cdf >= 0.0
            and self.start_pref_ados >= 0.0
            and self.limit_pref_ados >= 0.0
            and self.start_pref_acdf >= 0.0
            and self.limit_pref_acdf >= 0.0
        ), "Can not assign negative weight to `pref` and `pref_atomic`"

        self.has_dos = start_pref_dos != 0.0 or limit_pref_dos != 0.0
        self.has_cdf = start_pref_cdf != 0.0 or limit_pref_cdf != 0.0
        self.has_ados = start_pref_ados != 0.0 or limit_pref_ados != 0.0
        self.has_acdf = start_pref_acdf != 0.0 or limit_pref_acdf != 0.0

        assert self.has_dos or self.has_cdf or self.has_ados or self.has_acdf, (
            "Can not assign zero weight to all pref terms"
        )

    def call(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        r"""Evaluate the weighted DOS and cumulative-DOS objective.

        The cumulative terms use :math:`C_k=\sum_{q\le k}D_q`; local terms
        are averaged only over real atoms when a mask is present.
        """
        ratio = learning_rate / self.starter_learning_rate
        loss = 0
        more_loss = {}
        for term, atomic, cumulative in (
            ("ados", True, False),
            ("acdf", True, True),
            ("dos", False, False),
            ("cdf", False, True),
        ):
            if not getattr(self, f"has_{term}"):
                continue
            key = "atom_dos" if atomic else "dos"
            if key not in model_dict or key not in label_dict:
                continue
            frames = label_frames(label_dict, key)
            mse, rmse = tensor_mse(
                model_dict[key],
                label_dict[key],
                self.numb_dos,
                natoms,
                model_dict.get("mask"),
                frames,
                atomic=atomic,
                cumulative=cumulative,
            )
            limit = getattr(self, f"limit_pref_{term}")
            start = getattr(self, f"start_pref_{term}")
            loss += (limit + (start - limit) * ratio) * mse
            scope = "local" if atomic else "global"
            metric = "cdf" if cumulative else "dos"
            more_loss[f"rmse_{scope}_{metric}"] = self.display_if_exist(
                rmse, has_labels(frames)
            )
        xp = array_api_compat.array_namespace(next(iter(model_dict.values())))
        more_loss["rmse"] = xp.sqrt(loss)
        return loss, more_loss

    @property
    def training_metric_names(self) -> tuple[str, ...]:
        """Return configured global and atomic DOS/CDF metrics."""
        names = tuple(
            name
            for name, enabled in (
                ("rmse_global_dos", self.has_dos),
                ("rmse_global_cdf", self.has_cdf),
                ("rmse_local_dos", self.has_ados),
                ("rmse_local_cdf", self.has_acdf),
            )
            if enabled
        )
        return ("rmse", *names)

    @property
    def metric_labels(self) -> dict[str, tuple[str, ...]]:
        """DOS and its cumulative distribution share the same labels."""
        return {
            name: ("atom_dos",) if name.startswith("rmse_local_") else ("dos",)
            for name in self.training_metric_names
            if name != "rmse"
        }

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        label_requirement = []
        if self.has_ados or self.has_acdf:
            label_requirement.append(
                DataRequirementItem(
                    "atom_dos",
                    ndof=self.numb_dos,
                    atomic=True,
                    must=False,
                    high_prec=False,
                )
            )
        if self.has_dos or self.has_cdf:
            label_requirement.append(
                DataRequirementItem(
                    "dos",
                    ndof=self.numb_dos,
                    atomic=False,
                    must=False,
                    high_prec=False,
                )
            )
        return label_requirement

    def serialize(self) -> dict:
        """Serialize the loss module."""
        return {
            "@class": "DOSLoss",
            "@version": 1,
            "starter_learning_rate": self.starter_learning_rate,
            "numb_dos": self.numb_dos,
            "start_pref_dos": self.start_pref_dos,
            "limit_pref_dos": self.limit_pref_dos,
            "start_pref_cdf": self.start_pref_cdf,
            "limit_pref_cdf": self.limit_pref_cdf,
            "start_pref_ados": self.start_pref_ados,
            "limit_pref_ados": self.limit_pref_ados,
            "start_pref_acdf": self.start_pref_acdf,
            "limit_pref_acdf": self.limit_pref_acdf,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "DOSLoss":
        """Deserialize the loss module."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        return cls(**data)
