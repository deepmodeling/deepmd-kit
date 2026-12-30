# SPDX-License-Identifier: LGPL-3.0-or-later
"""Local and global supervision of tensors and spectra."""

import math
from dataclasses import (
    dataclass,
)

import array_api_compat

from deepmd.data.fields import (
    DataRequirementItem,
    canonical_data_key,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
    has_labels,
    label_frames,
)
from deepmd.train.loss.base import (
    Loss,
    prefactor,
)
from deepmd.train.loss.reduction import (
    frame_atom_counts,
    label_atoms,
    mask_rows,
    observed_mean,
)


@dataclass(frozen=True)
class _Term:
    """One comparison between a public output and its dataset field."""

    prediction: str
    label: str
    metric: str
    atomic: bool
    start: float
    limit: float
    cumulative: bool = False


class _TensorLoss(Loss):
    """Bind enabled comparisons and their sampling units before training."""

    def __init__(
        self,
        width: int,
        terms: tuple[_Term, ...],
        starter_learning_rate: float,
        enable_atomic_weight: bool = False,
    ) -> None:
        if not 0 < starter_learning_rate < math.inf:
            raise ValueError("starter_learning_rate must be finite and positive.")
        self.width = width
        self.starter_learning_rate = starter_learning_rate
        self.terms = tuple(term for term in terms if term.start or term.limit)
        if not self.terms:
            raise ValueError("At least one tensor loss weight must be positive.")
        self._labels = {}
        self._metrics = {"rmse": Diagnostic("objective")}
        for term in self.terms:
            if not all(0 <= weight < math.inf for weight in (term.start, term.limit)):
                raise ValueError(
                    f"Expected finite nonnegative weights for {term.metric}."
                )
            # A spectrum and its cumulative distribution share one label.
            key = canonical_data_key(term.label, atomic=term.atomic)
            self._labels[key] = DataRequirementItem(
                term.label, width, atomic=term.atomic
            )
            unit = "atom" if term.atomic else "populated"
            self._metrics[term.metric] = Diagnostic(unit, (key,))
        self.weighted = enable_atomic_weight and any(t.atomic for t in self.terms)
        if self.weighted:
            self._labels["atom_weight"] = DataRequirementItem(
                "atomic_weight", 1, atomic=True, default=1.0, source_policy="default"
            )

    @property
    def required_outputs(self) -> frozenset[str]:
        return frozenset(term.prediction for term in self.terms)

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        return list(self._labels.values())

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        return self._metrics

    def __call__(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        """Average local errors over sites and global errors over populated frames.

        The global objective compares totals. Its diagnostic reports the
        error per atom, with each frame normalized by its own atom count.
        """
        xp = array_api_compat.array_namespace(model_dict[self.terms[0].prediction])
        ratio = learning_rate / self.starter_learning_rate
        loss = 0
        metrics = {}
        for term in self.terms:
            (key,) = self._metrics[term.metric].labels
            frames = label_frames(label_dict, key)
            prediction = xp.reshape(model_dict[term.prediction], (-1, self.width))
            target = xp.reshape(label_dict[key], prediction.shape)
            if term.cumulative:
                prediction = xp.cumulative_sum(prediction, axis=-1)
                target = xp.cumulative_sum(target, axis=-1)

            diff = prediction - target
            if term.atomic:
                nodes = label_atoms(frames, model_dict.get("mask"), natoms)
                diff = mask_rows(diff, nodes)
                if self.weighted:
                    weights = xp.reshape(label_dict["atom_weight"], (-1, 1))
                    diff = diff * mask_rows(weights, nodes)
                mse = observed_mean(xp.square(diff), nodes)
                rmse = xp.sqrt(mse)
            else:
                # Accumulate counts and squares in at least single precision.
                if xp.finfo(diff.dtype).bits < 32:
                    diff = xp.astype(diff, xp.float32)
                counts = frame_atom_counts(model_dict, diff.dtype)
                valid = frames if counts is None else (counts > 0) & frames
                diff = mask_rows(diff, valid)
                squared = xp.square(diff)
                mse = observed_mean(squared, valid)
                if counts is None:
                    rmse = xp.sqrt(mse) / natoms
                else:
                    scale = xp.clip(counts, 1.0, None)[:, None]
                    rmse = xp.sqrt(observed_mean(squared / xp.square(scale), valid))
            loss += prefactor(term.start, term.limit, ratio) * mse
            metrics[term.metric] = self.display_if_exist(rmse, has_labels(frames))

        metrics["rmse"] = xp.sqrt(loss)
        return loss, metrics


@Loss.register("tensor")
class TensorLoss(_TensorLoss):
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
    """

    def __init__(
        self,
        tensor_name: str,
        tensor_size: int,
        label_name: str,
        pref_atomic: float = 0.0,
        pref: float = 0.0,
        enable_atomic_weight: bool = False,
    ) -> None:
        super().__init__(
            tensor_size,
            (
                _Term(
                    tensor_name,
                    f"atomic_{label_name}",
                    f"rmse_local_{tensor_name}",
                    True,
                    pref_atomic,
                    pref_atomic,
                ),
                _Term(
                    f"global_{tensor_name}",
                    label_name,
                    f"rmse_global_{tensor_name}",
                    False,
                    pref,
                    pref,
                ),
            ),
            starter_learning_rate=1.0,
            enable_atomic_weight=enable_atomic_weight,
        )


@Loss.register("dos")
class DOSLoss(_TensorLoss):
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
    ) -> None:
        super().__init__(
            numb_dos,
            (
                _Term(
                    "atom_dos",
                    "atom_dos",
                    "rmse_local_dos",
                    True,
                    start_pref_ados,
                    limit_pref_ados,
                ),
                _Term(
                    "atom_dos",
                    "atom_dos",
                    "rmse_local_cdf",
                    True,
                    start_pref_acdf,
                    limit_pref_acdf,
                    cumulative=True,
                ),
                _Term(
                    "dos",
                    "dos",
                    "rmse_global_dos",
                    False,
                    start_pref_dos,
                    limit_pref_dos,
                ),
                _Term(
                    "dos",
                    "dos",
                    "rmse_global_cdf",
                    False,
                    start_pref_cdf,
                    limit_pref_cdf,
                    cumulative=True,
                ),
            ),
            starter_learning_rate=starter_learning_rate,
        )
