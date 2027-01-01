# SPDX-License-Identifier: LGPL-3.0-or-later
"""Local and global supervision of tensors and spectra."""

from dataclasses import (
    dataclass,
    field,
)
from typing import (
    Any,
)

import array_api_compat

from deepmd.data.reading.columns import (
    canonical_data_key,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_output_kind,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    TENSOR_OUTPUT_KINDS,
    readout_names,
)
from deepmd.tensors.array_api import (
    Array,
)
from deepmd.train.loss.supervision.definition import (
    Loss,
    check_schedule,
    prefactor,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
    Diagnostic,
    frame_atom_counts,
    has_labels,
    label_atoms,
    label_frames,
    mask_rows,
    observed_mean,
    record_atoms,
    supervised_sum,
    work_precision,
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
    key: str = field(init=False)

    def __post_init__(self) -> None:
        key = canonical_data_key(self.label, atomic=self.atomic)
        object.__setattr__(self, "key", key)


class _TensorLoss(Loss):
    """Bind enabled comparisons and their sampling units before training."""

    def __init__(
        self,
        width: int,
        terms: tuple[_Term, ...],
        starter_learning_rate: float,
        enable_atomic_weight: bool = False,
    ) -> None:
        if width <= 0:
            raise ValueError("Tensor output width must be positive.")
        self.width = width
        self.starter_learning_rate = starter_learning_rate
        self.terms = tuple(term for term in terms if term.start or term.limit)
        check_schedule(starter_learning_rate, ((t.start, t.limit) for t in self.terms))
        self.required_outputs = frozenset(term.prediction for term in self.terms)
        self._labels = {}
        self.weighted = enable_atomic_weight and any(t.atomic for t in self.terms)
        schedule = tuple((t.metric, t.start, t.limit) for t in self.terms)
        self._metrics = {
            "rmse": Diagnostic(
                "objective",
                convention=(starter_learning_rate, schedule),
                reduction="rms",
            )
        }
        for term in self.terms:
            # A spectrum and its cumulative distribution share one label.
            self._labels[term.key] = DataRequirementItem(
                term.label, width, atomic=term.atomic
            )
            unit = "atom" if term.atomic else "populated"
            self._metrics[term.metric] = Diagnostic(
                unit,
                (term.key,),
                term.atomic and self.weighted,
                reduction="rms",
            )
        if self.weighted:
            self._labels["atom_weight"] = DataRequirementItem(
                "atomic_weight", 1, atomic=True, default=1.0, source_policy="default"
            )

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
        *,
        supervised_positions: dict[str, Array | bool] | None = None,
        report: BatchMetrics | None = None,
    ) -> tuple[Array, dict[str, Array]]:
        """Average local errors over sites and global errors over populated frames.

        The global objective compares totals. Its diagnostic reports the
        error per atom, with each frame normalized by its own atom count.
        """
        xp = array_api_compat.array_namespace(model_dict[self.terms[0].prediction])
        ratio = learning_rate / self.starter_learning_rate
        terms = []
        metrics = {}
        for term in self.terms:
            frames = label_frames(label_dict, term.key)
            prediction = xp.reshape(model_dict[term.prediction], (-1, self.width))
            target = xp.reshape(label_dict[term.key], prediction.shape)
            diff = work_precision(prediction) - work_precision(target)
            if term.atomic:
                valid = label_atoms(frames, model_dict.get("mask"), natoms)
                record_atoms(
                    supervised_positions, term.prediction, valid, natoms, packed=False
                )
            else:
                counts = frame_atom_counts(model_dict, diff.dtype)
                valid = (
                    frames
                    if counts is None or frames is False
                    else (counts > 0) & frames
                )
                if supervised_positions is not None and valid is not False:
                    supervised_positions[term.prediction] = valid
            diff = mask_rows(diff, valid)
            if term.cumulative:
                diff = xp.cumulative_sum(diff, axis=-1)
            if term.atomic and self.weighted:
                weights = xp.reshape(label_dict["atom_weight"], (-1, 1))
                diff = diff * mask_rows(weights, valid)
            squared = xp.square(diff)
            mse = observed_mean(squared, valid)
            normalized = squared
            if term.atomic:
                rmse = xp.sqrt(mse)
            else:
                scale = (
                    natoms if counts is None else xp.clip(counts, 1.0, None)[:, None]
                )
                normalized = squared / (scale * scale)
                rmse = xp.sqrt(observed_mean(normalized, valid))
            if report is not None:
                report.add(
                    term.metric,
                    normalized,
                    valid,
                    "rms",
                    domain="atom" if term.atomic else "frame",
                )
            terms.append(
                (term.prediction, prefactor(term.start, term.limit, ratio) * mse)
            )
            metrics[term.metric] = self.display_if_exist(rmse, has_labels(frames))

        loss = supervised_sum(terms, supervised_positions)
        if report is not None:
            report.objective(loss)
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

    The local mean omits padding. The global loss compares frame totals.
    The global RMSE divides each labeled frame's residual by its included
    atom count before taking the root mean square. Frames with no included
    atoms are omitted. Without per-frame counts or masks, each frame uses
    the same ``natoms``.

    Parameters
    ----------
    tensor_name : str
        The name of the tensor in model predictions.
    tensor_size : int
        The size (dimension) of the tensor.
    label_name : str
        The name of the tensor in labels.
    pref_atomic : float
        Weight of the local tensor error.
    pref : float
        Weight of the frame tensor error.
    enable_atomic_weight : bool
        Multiply each local residual by the corresponding atomic weight.
    global_tensor_name : str, optional
        Public key of the frame-reduced tensor prediction. When omitted, it is
        derived from ``label_name`` and ``tensor_name`` through
        :func:`deepmd.dpmodel.fitting.projection.site_outputs.readout_names`.
    """

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> "TensorLoss":
        """Bind prediction keys, label stem and width from the model output."""
        kind = model_output_kind(model)
        if kind not in TENSOR_OUTPUT_KINDS:
            raise ValueError(
                f"TensorLoss requires a dipole or polar model, got output kind {kind!r}."
            )
        readout = model.model_output_def().readout(kind)
        if readout is None:
            raise ValueError(f"Expected a reduced tensor readout for {kind!r}.")
        params.update(
            tensor_name=readout.atomic,
            label_name=readout.field.name,
            tensor_size=readout.field.size,
            global_tensor_name=readout.frame,
        )
        return cls(**params)

    def __init__(
        self,
        tensor_name: str,
        tensor_size: int,
        label_name: str,
        pref_atomic: float = 0.0,
        pref: float = 0.0,
        enable_atomic_weight: bool = False,
        *,
        global_tensor_name: str | None = None,
    ) -> None:
        if global_tensor_name is None:
            if tensor_name not in TENSOR_OUTPUT_KINDS:
                raise ValueError(
                    f"Expected tensor_name in {sorted(TENSOR_OUTPUT_KINDS)} or an "
                    f"explicit global_tensor_name, got {tensor_name!r}."
                )
            _, global_tensor_name = readout_names(label_name, tensor_name)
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
                    global_tensor_name,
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

    The start weight applies at ``starter_learning_rate`` and the limit
    weight at zero learning rate. Direct construction enables global DOS
    and cumulative DOS by default. The training configuration enables only
    site-projected DOS by default.

    Parameters
    ----------
    starter_learning_rate : float
        Reference rate :math:`\eta_0`, set by ``learning_rate.start_lr`` in
        the training configuration.
    numb_dos : int
        Number of DOS bins.
    start_pref_dos, limit_pref_dos : float
        Weights of the global DOS error.
    start_pref_cdf, limit_pref_cdf : float
        Weights of the cumulative global DOS error.
    start_pref_ados, limit_pref_ados : float
        Weights of the site-projected DOS error.
    start_pref_acdf, limit_pref_acdf : float
        Weights of the cumulative site-projected DOS error.
    """

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> "DOSLoss":
        """Match the spectral width and weight schedule to this task."""
        kind = model_output_kind(model)
        if kind != "dos":
            raise ValueError(f"DOSLoss requires a DOS model, got output kind {kind!r}.")
        readout = model.model_output_def().readout(kind)
        if readout is None:
            raise ValueError("Expected a reduced DOS readout.")
        params.update(
            starter_learning_rate=start_lr,
            numb_dos=readout.field.size,
        )
        return cls(**params)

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
        atomic_name, frame_name = readout_names("dos", "dos")
        super().__init__(
            numb_dos,
            (
                _Term(
                    atomic_name,
                    "atom_dos",
                    "rmse_local_dos",
                    True,
                    start_pref_ados,
                    limit_pref_ados,
                ),
                _Term(
                    atomic_name,
                    "atom_dos",
                    "rmse_local_cdf",
                    True,
                    start_pref_acdf,
                    limit_pref_acdf,
                    cumulative=True,
                ),
                _Term(
                    frame_name,
                    "dos",
                    "rmse_global_dos",
                    False,
                    start_pref_dos,
                    limit_pref_dos,
                ),
                _Term(
                    frame_name,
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
