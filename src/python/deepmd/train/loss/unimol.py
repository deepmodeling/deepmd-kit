# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Uni-Mol v1 molecular-pretraining objective.

Ported from Uni-Mol (https://github.com/deepmodeling/Uni-Mol) at commit 90f52c4,
MIT licensed:

    Copyright (c) DP Technology
    This source code is licensed under the MIT license found in the LICENSE
    file in the root directory of that source tree.

The default weights are 1 for element prediction, 5 for coordinate denoising,
10 for distance prediction and 0.01 for each of the two norm regularizers
computed by the backbone.
"""

from typing import (
    Any,
)

import array_api_compat

from deepmd.config.loss import (
    check_smooth_l1_beta,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_check_all,
    xp_scatter_sum,
)
from deepmd.dpmodel.descriptor.unimol import (
    UNIMOL_MASK_TOKEN,
    UNIMOL_SPECIAL_TOKENS,
)
from deepmd.metrics.reduction import (
    Diagnostic,
    label_frames,
)
from deepmd.train.loss.base import (
    Loss,
)
from deepmd.train.loss.reduction import (
    BatchMetrics,
    mask_rows,
    observed_mean,
    smooth_l1_error,
    supervised_sum,
    work_precision,
)
from deepmd.train.loss.unimol_transform import (
    UniMolFrameTransform,
)

# Uni-Mol v1 uses fixed distance statistics for every training set.
DIST_MEAN = 6.312581655060595
DIST_STD = 3.3899264663911888


def _frame_penalty(value: Array, weights: Array | None, frames: Array | bool) -> Array:
    """Reduce repeated atomic copies to one penalty per observed molecule."""
    xp = array_api_compat.array_namespace(value)
    value = work_precision(value)
    if value.ndim == 0 or value.shape == (1,):
        if weights is not None:
            value = xp.broadcast_to(value, (weights.shape[0],))
        elif getattr(frames, "ndim", 0):
            value = xp.broadcast_to(value, frames.shape)
        else:
            value = xp.reshape(value, (1,))
    rows = xp.reshape(value, (value.shape[0], -1))
    if weights is None:
        return xp.mean(mask_rows(rows, frames), axis=1)
    return xp.sum(xp.where(weights > 0, rows, 0.0) * weights, axis=1)


def _token_mask_from_atoms(mask: Array, ncol: int) -> Array:
    """Mark the non-padding token columns: BOS, the real atoms, then EOS."""
    xp = array_api_compat.array_namespace(mask)
    n_real = xp.sum(xp.astype(mask, xp.int64), axis=-1)
    positions = xp.arange(ncol, dtype=xp.int64, device=array_api_compat.device(mask))[
        None, :
    ]
    return xp.astype(positions < (n_real + 2)[:, None], xp.int64)


def _clean_distances(
    coord_target: Array, mask: Array, ncol: int, rows: tuple[Array, ...]
) -> Array:
    """Distances from selected atoms to all token columns, including BOS and EOS.

    Storing this as a label would cost O(natoms^2) per frame, so it is derived
    here instead. The two virtual tokens sit at the origin, which is the
    centroid of the clean coordinates because the transform centres them.
    """
    coord_target = work_precision(coord_target)
    xp = array_api_compat.array_namespace(coord_target)
    nf = coord_target.shape[0]
    real = xp.astype(mask, xp.bool, copy=False)[..., None]
    atoms = xp.where(real, coord_target, 0.0)
    # Rows retain the input atom order. Columns count only real atoms after
    # BOS, so padding contributes zero to the preceding token and EOS stays zero.
    columns = xp.cumulative_sum(xp.astype(real, xp.int64), axis=1)
    dev = array_api_compat.device(coord_target)
    tokens = xp.zeros((nf, ncol, 3), dtype=coord_target.dtype, device=dev)
    tokens = xp_scatter_sum(tokens, 1, xp.broadcast_to(columns, atoms.shape), atoms)
    diff = atoms[rows][:, None, :] - tokens[rows[0]]
    return xp.sqrt(xp.sum(diff**2, axis=-1))


def _masked_nll(logits: Array, target: Array) -> Array:
    """Evaluate log-softmax in float32 for half-precision pretraining."""
    xp = array_api_compat.array_namespace(logits)
    logits = xp.astype(logits, xp.float32)
    x_max = xp.max(logits, axis=-1, keepdims=True)
    shifted = logits - x_max
    log_probs = shifted - xp.log(xp.sum(xp.exp(shifted), axis=-1, keepdims=True))
    picked = xp.take_along_axis(log_probs, xp.reshape(target, (-1, 1)), axis=1)
    return -picked


@Loss.register("unimol")
class UniMolLoss(Loss):
    r"""Uni-Mol v1 self-supervised pretraining loss.

    .. math::

       L = w_t L_\text{token} + w_c L_\text{coord} + w_d L_\text{dist}
           + w_x L_{\|x\|} + w_p L_{\|\Delta p\|}

    Prediction losses average over selected positions across the batch.
    The norm regularizers average the per-frame penalties.

    Parameters
    ----------
    masked_token_loss : float
        Weight of the element-prediction term.
    masked_coord_loss : float
        Weight of the coordinate-denoising term.
    masked_dist_loss : float
        Weight of the distance-prediction term.
    x_norm_loss : float
        Weight of the node-norm regularizer.
    delta_pair_repr_norm_loss : float
        Weight of the pair-delta-norm regularizer.
    beta : float
        Finite, nonnegative smooth L1 transition point for the coordinate
        and distance terms. Zero gives the absolute error.
    pad_idx : int
        Token ID for unselected or padded sites in direct calls. Training
        uses the padding ID from the descriptor's vocabulary.
    mask_prob : float
        Expected fraction of atoms selected as prediction targets.
    leave_unmasked_prob, random_token_prob : float
        Probabilities of retaining the original token or sampling a random
        element at a selected site. Other selected sites receive ``[MASK]``.
    noise_type : str
        Coordinate noise distribution for replaced atoms, as defined by
        :func:`deepmd.train.loss.unimol_transform.mask_points`.
    noise : float
        Scale of the coordinate noise in Å.
    data_seed : int
        Seed for frame corruption, independent of the model initialization.
    """

    output_kind = "unimol_pretrain"
    _type_map_tokens: list[str] | None = None

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> "UniMolLoss":
        """Bind the token vocabulary and retain per-molecule norm penalties."""
        cls._check_output_kind(model)
        available = model.translated_output_def()
        descriptor = model.get_descriptor()
        params["pad_idx"] = descriptor.pad_idx
        objective = cls(**params)
        for output, option in (
            ("token_logits", "mask_token_head"),
            ("coord_update", "coord_head"),
            ("pair_dist", "dist_head"),
        ):
            if output in objective.required_outputs and output not in available:
                raise ValueError(
                    f"Uni-Mol loss requires {output!r}. Enable fitting_net.{option} "
                    "or set the corresponding loss weight to zero."
                )
        if "token_logits" in objective.required_outputs:
            # Clean targets are elements. Mask and sequence markers occur
            # only on the input side of the denoising objective.
            elements = set(model.get_type_map()).difference(
                UNIMOL_SPECIAL_TOKENS, [UNIMOL_MASK_TOKEN]
            )
            width = available["token_logits"].shape[0]
            for index, symbol in enumerate(descriptor.vocabulary):
                if symbol in elements and index >= width:
                    raise ValueError(
                        f"Uni-Mol token {symbol!r} has index {index}, outside "
                        f"fitting_net.n_token={width}. Increase the token head width."
                    )
        objective._type_map_tokens = descriptor.vocabulary
        model.get_fitting_net().per_frame_norms = True
        return objective

    def __init__(
        self,
        masked_token_loss: float = 1.0,
        masked_coord_loss: float = 5.0,
        masked_dist_loss: float = 10.0,
        x_norm_loss: float = 0.01,
        delta_pair_repr_norm_loss: float = 0.01,
        beta: float = 1.0,
        pad_idx: int = 0,
        mask_prob: float = 0.15,
        leave_unmasked_prob: float = 0.05,
        random_token_prob: float = 0.05,
        noise_type: str = "uniform",
        noise: float = 1.0,
        data_seed: int = 1,
    ) -> None:
        check_smooth_l1_beta(beta)
        self.masked_token_loss = masked_token_loss
        self.masked_coord_loss = masked_coord_loss
        self.masked_dist_loss = masked_dist_loss
        self.x_norm_loss = x_norm_loss
        self.delta_pair_repr_norm_loss = delta_pair_repr_norm_loss
        self.beta = beta
        self.pad_idx = pad_idx
        self.mask_prob = mask_prob
        self.leave_unmasked_prob = leave_unmasked_prob
        self.random_token_prob = random_token_prob
        self.noise_type = noise_type
        self.noise = noise
        self.data_seed = data_seed
        terms = (
            ("token_logits", "token_loss", masked_token_loss),
            ("coord_update", "coord_loss", masked_coord_loss),
            ("pair_dist", "dist_loss", masked_dist_loss),
            ("x_norm", "x_norm_loss", x_norm_loss),
            ("delta_pair_norm", "delta_pair_norm_loss", delta_pair_repr_norm_loss),
        )
        self._terms = [(key, name, weight) for key, name, weight in terms if weight > 0]
        self.required_outputs = frozenset({"mask", *(key for key, _, _ in self._terms)})
        units = {
            "token_logits": "token",
            "coord_update": "coordinate",
            "pair_dist": "distance",
            "x_norm": "molecule",
            "delta_pair_norm": "molecule",
        }
        self._metrics = {
            name: Diagnostic(
                units[key],
                convention=beta if key in ("coord_update", "pair_dist") else None,
            )
            for key, name, _ in self._terms
        }
        if not self._metrics:
            raise ValueError(
                "UniMol training requires at least one positive loss weight."
            )

        self._metrics["pretrain_loss"] = Diagnostic(
            "step", convention=tuple(self._terms)
        )

    def finish_validation(self, metrics: dict[str, tuple[float, float]]) -> None:
        """Weight the independently pooled means once per validation window."""
        observed = [
            weight * metrics[name][0]
            for _, name, weight in self._terms
            if metrics[name][1] > 0
        ]
        metrics["pretrain_loss"] = (
            (sum(observed), 1.0) if observed else (float("nan"), 0.0)
        )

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
        """Evaluate the enabled prediction and regularization terms.

        Training uses rectangular batches. ``token_logits`` has shape
        ``(nf, nloc, n_token)`` and each norm regularizer has shape
        ``(nf, nloc, 1)``. The real-atom ``mask`` has shape ``(nf, nloc)``.
        Only frames selected by ``frame_mask`` contribute. Prediction terms
        select real rows whose token target differs from ``pad_idx``.
        Bind the objective with ``from_config`` before evaluating the model
        to retain separate norm penalties for masked training and validation.

        Training derives distance targets from clean ``unimol_coord_target``
        coordinates and the real-atom mask. Distance columns include the
        initial token, the real atoms in order and the final token. Both
        virtual tokens are at the origin.

        Direct callers may supply two-dimensional logits already gathered
        in selection order, per-frame or already reduced scalar regularizers,
        a column mask ``unimol_token_mask`` with shape ``(nf, ncol)`` and unnormalized
        ``unimol_dist_target`` distances with shape ``(nf, nloc, ncol)``.
        Deriving either distance field requires the real-atom mask.
        """
        del learning_rate, natoms, mae
        mask = model_dict.get("mask")
        frames = label_frames(label_dict)
        if (
            self.masked_token_loss > 0
            or self.masked_coord_loss > 0
            or self.masked_dist_loss > 0
        ):
            token_target = label_dict["unimol_token_target"]
            xp = array_api_compat.array_namespace(token_target)
            selected = token_target != self.pad_idx
            if mask is not None:
                selected = selected & xp.astype(mask, xp.bool, copy=False)
            active = frames[:, None] if getattr(frames, "ndim", 0) else frames
            observed = selected if active is True else selected & active
            rows = xp.nonzero(observed)
            if supervised_positions is not None:
                for name in ("token_logits", "coord_update", "pair_dist"):
                    if name in self.required_outputs:
                        supervised_positions[name] = observed
        metrics = {}

        def record(name: str, values: Array, valid: Array | bool = True) -> None:
            if report is not None:
                report.add(name, values, valid)
            metrics[name] = observed_mean(values, valid)

        if self.masked_token_loss > 0:
            logits = model_dict["token_logits"]
            if logits.ndim == 3:
                logits = logits[rows]
            elif logits.ndim != 2:
                raise ValueError(f"Expected 2D or 3D token_logits, got {logits.shape}.")
            elif logits.shape[0] != rows[0].shape[0]:
                # Preselected rows can precede frame filtering in direct calls.
                atoms = xp.nonzero(selected)
                if logits.shape[0] != atoms[0].shape[0]:
                    raise ValueError(
                        f"Expected one token_logits row per selected atom "
                        f"({atoms[0].shape[0]} before frame masking, "
                        f"{rows[0].shape[0]} after), got {logits.shape[0]}."
                    )
                logits = logits[xp.nonzero((selected & active)[atoms])]
            record("token_loss", _masked_nll(logits, token_target[rows]))
        if self.masked_coord_loss > 0:
            coord_pred = model_dict["coord_update"][rows]
            coord_label = label_dict["unimol_coord_target"][rows]
            residual = work_precision(coord_pred) - work_precision(coord_label)
            record("coord_loss", smooth_l1_error(residual, self.beta))
        if self.masked_dist_loss > 0:
            # Each selected atom contributes its entire unpadded row,
            # including the diagonal and both virtual token columns.
            token_mask = label_dict.get("unimol_token_mask")
            if token_mask is None:
                token_mask = _token_mask_from_atoms(mask, mask.shape[1] + 2)
            columns = token_mask[rows[0]]
            ncol = columns.shape[1]
            prediction = model_dict["pair_dist"]
            dist_target = label_dict.get("unimol_dist_target")
            width = prediction.shape[-1]
            if dist_target is not None:
                width = min(width, dist_target.shape[-1])
            if width < ncol:
                xp_check_all(
                    columns[:, width:] == 0,
                    f"pair_dist and its target must cover every selected token "
                    f"column, got only {width} columns.",
                )
            distances = (
                _clean_distances(
                    label_dict["unimol_coord_target"],
                    mask,
                    max(ncol, mask.shape[1] + 2),
                    rows,
                )
                if dist_target is None
                else dist_target[..., :ncol][rows]
            )
            pairs = xp.nonzero(columns)
            dist_label = (work_precision(distances[pairs]) - DIST_MEAN) / DIST_STD
            residual = work_precision(prediction[..., :ncol][rows][pairs]) - dist_label
            record("dist_loss", smooth_l1_error(residual, self.beta))
        weights = None
        if mask is not None and (
            self.x_norm_loss > 0 or self.delta_pair_repr_norm_loss > 0
        ):
            xp = array_api_compat.array_namespace(mask)
            # The atomic output repeats each penalty N times. Its N rows
            # together carry one share of the mean over selected molecules.
            key = "x_norm" if self.x_norm_loss > 0 else "delta_pair_norm"
            dtype = xp.result_type(model_dict[key].dtype, xp.float32)
            sites = mask_rows(xp.astype(mask, dtype), frames)
            counts = xp.sum(sites, axis=1, keepdims=True)
            weights = sites / xp.clip(counts, 1.0, None)
            frames = counts[:, 0] > 0
        for key, name in (
            ("x_norm", "x_norm_loss"),
            ("delta_pair_norm", "delta_pair_norm_loss"),
        ):
            if key in self.required_outputs:
                if supervised_positions is not None:
                    supervised_positions[key] = frames
                record(name, _frame_penalty(model_dict[key], weights, frames), frames)
        terms = [(key, weight * metrics[name]) for key, name, weight in self._terms]
        loss = supervised_sum(terms, supervised_positions)
        metrics["pretrain_loss"] = loss
        if report is not None and report.per_step:
            report.available["pretrain_loss"] = report.observed()
        return loss, metrics

    def frame_transform(
        self, type_map: list[str], stream: str = "default", *, validation: bool = False
    ) -> UniMolFrameTransform:
        """Build Uni-Mol's corruption, which also produces the labels.

        The stream identifies the task and split. The sampler identifies each
        visit independently of the decoder that processes the frame.
        """
        return UniMolFrameTransform(
            type_map,
            type_map_tokens=self._type_map_tokens,
            seed=self.data_seed,
            stream=stream,
            mask_prob=self.mask_prob,
            leave_unmasked_prob=self.leave_unmasked_prob,
            random_token_prob=self.random_token_prob,
            noise_type=self.noise_type,
            noise=self.noise,
        )

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Return the enabled pretraining diagnostics in evaluation order."""
        return self._metrics

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Labels produced by the Uni-Mol data transform, not by a simulation."""
        return [
            DataRequirementItem("unimol_token_target", ndof=1, atomic=True, must=True),
            DataRequirementItem("unimol_coord_target", ndof=3, atomic=True, must=True),
        ]
