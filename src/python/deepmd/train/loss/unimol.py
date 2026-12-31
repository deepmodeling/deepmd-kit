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
    xp_scatter_sum,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
)
from deepmd.train.loss.base import (
    Loss,
)
from deepmd.train.loss.reduction import (
    mask_rows,
    observed_mean,
    smooth_l1_error,
)
from deepmd.train.loss.unimol_transform import (
    UniMolFrameTransform,
)

# Uni-Mol v1 uses fixed distance statistics for every training set.
DIST_MEAN = 6.312581655060595
DIST_STD = 3.3899264663911888


def _mean_smooth_l1(pred: Array, label: Array, beta: float) -> Array:
    """Average the smooth L1 error over selected components."""
    elementwise = smooth_l1_error(pred - label, beta)
    return observed_mean(elementwise, None)


def _batch_scalar(value: Array, mask: Array | None) -> Array:
    """Recover the batch mean of a norm regularizer from its real atom rows.

    The backbone averages within each frame and then across frames. The
    atomic output interface broadcasts that scalar over the local atoms.
    """
    xp = array_api_compat.array_namespace(value)
    if value.ndim <= 1:
        return xp.reshape(value, ())
    if mask is None:
        return xp.mean(value)
    sites = xp.reshape(xp.astype(mask, xp.bool, copy=False), (-1,))
    return observed_mean(mask_rows(xp.reshape(value, (-1,)), sites), sites)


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
    return -observed_mean(picked, None)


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

    _type_map_tokens: list[str] | None = None

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> "UniMolLoss":
        """Use the model's token order for label generation and selection."""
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
        objective._type_map_tokens = descriptor.vocabulary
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
        self.required_outputs = frozenset(
            {"mask", *(key for key, _, weight in terms if weight > 0)}
        )
        self._metrics = {
            name: Diagnostic("step") for _, name, weight in terms if weight > 0
        }
        if not self._metrics:
            raise ValueError(
                "UniMol training requires at least one positive loss weight."
            )
        self.may_have_unused_parameters = not (
            masked_token_loss > 0 and masked_coord_loss > 0 and masked_dist_loss > 0
        )

    def __call__(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        """Evaluate the enabled prediction and regularization terms.

        Training uses rectangular batches. ``token_logits`` has shape
        ``(nf, nloc, n_token)`` and each norm regularizer has shape
        ``(nf, nloc, 1)``. The real-atom ``mask`` has shape ``(nf, nloc)``.
        Prediction terms select real rows whose token target differs from
        ``pad_idx``. The real-atom mask excludes padding from the norm terms.

        Training derives distance targets from clean ``unimol_coord_target``
        coordinates and the real-atom mask. Distance columns include the
        initial token, the real atoms in order and the final token. Both
        virtual tokens are at the origin.

        Direct callers may supply two-dimensional logits already gathered
        in selection order, scalar regularizers, a column selection
        ``unimol_token_mask`` with shape ``(nf, ncol)`` and unnormalized
        ``unimol_dist_target`` distances with shape ``(nf, nloc, ncol)``.
        Deriving either distance field requires the real-atom mask.
        """
        del learning_rate, natoms, mae
        mask = model_dict.get("mask")
        token_target = label_dict["unimol_token_target"]
        xp = array_api_compat.array_namespace(token_target)
        masked = token_target != self.pad_idx
        if mask is not None:
            masked = masked & xp.astype(mask, xp.bool, copy=False)
        rows = xp.nonzero(masked)
        more_loss = {}
        loss = None

        def add(term: Array, weight: float, name: str) -> None:
            nonlocal loss
            more_loss[name] = term
            loss = weight * term if loss is None else loss + weight * term

        if self.masked_token_loss > 0:
            logits = model_dict["token_logits"]
            if logits.ndim == 3:
                logits = logits[rows]
            add(
                _masked_nll(logits, token_target[rows]),
                self.masked_token_loss,
                "token_loss",
            )
        if self.masked_coord_loss > 0:
            coord_pred = model_dict["coord_update"][rows]
            coord_label = label_dict["unimol_coord_target"][rows]
            add(
                _mean_smooth_l1(
                    xp.reshape(coord_pred, (-1, 3)),
                    xp.reshape(coord_label, (-1, 3)),
                    self.beta,
                ),
                self.masked_coord_loss,
                "coord_loss",
            )
        if self.masked_dist_loss > 0:
            # Each selected atom contributes its entire unpadded row,
            # including the diagonal and both virtual token columns.
            ncol = model_dict["pair_dist"].shape[-1]
            token_mask = label_dict.get("unimol_token_mask")
            if token_mask is None:
                token_mask = _token_mask_from_atoms(mask, ncol)
            dist_target = label_dict.get("unimol_dist_target")
            distances = (
                _clean_distances(label_dict["unimol_coord_target"], mask, ncol, rows)
                if dist_target is None
                else dist_target[rows]
            )
            pairs = xp.nonzero(token_mask[rows[0]])
            dist_label = (distances[pairs] - DIST_MEAN) / DIST_STD
            add(
                _mean_smooth_l1(
                    model_dict["pair_dist"][rows][pairs], dist_label, self.beta
                ),
                self.masked_dist_loss,
                "dist_loss",
            )
        if self.x_norm_loss > 0:
            add(
                _batch_scalar(model_dict["x_norm"], mask),
                self.x_norm_loss,
                "x_norm_loss",
            )
        if self.delta_pair_repr_norm_loss > 0:
            add(
                _batch_scalar(model_dict["delta_pair_norm"], mask),
                self.delta_pair_repr_norm_loss,
                "delta_pair_norm_loss",
            )
        return loss, more_loss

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
