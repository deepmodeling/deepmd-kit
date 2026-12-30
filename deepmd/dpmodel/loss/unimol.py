# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Uni-Mol v1 molecular-pretraining objective.

Ported from Uni-Mol (https://github.com/deepmodeling/Uni-Mol) at commit 90f52c4,
MIT licensed:

    Copyright (c) DP Technology
    This source code is licensed under the MIT license found in the LICENSE
    file in the root directory of that source tree.

Five terms, with upstream's default weights from its README pretraining recipe:
element prediction (1), coordinate denoising (5), distance prediction (10), and
the two norm regularisers (0.01 each). The regularisers are produced by the
backbone, so the loss only weights them.
"""

from typing import (
    TYPE_CHECKING,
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
from deepmd.dpmodel.loss.loss import (
    Loss,
)
from deepmd.dpmodel.loss.reduction import (
    masked_atom_mean,
    smooth_l1_error,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.loss.unimol_transform import (
        UniMolFrameTransform,
    )

# Upstream normalises the distance target with these two constants
# (unimol/losses/unimol.py:17-18). They are hard-coded there, not fitted.
DIST_MEAN = 6.312581655060595
DIST_STD = 3.3899264663911888


def _mean_smooth_l1(pred: Array, label: Array, beta: float) -> Array:
    """Average the smooth L1 error over selected components."""
    xp = array_api_compat.array_namespace(pred)
    elementwise = smooth_l1_error(pred - label, beta)
    if 0 in elementwise.shape:
        # A rank with no selected sites contributes zero to this active
        # objective and still joins its gradient reduction.
        return xp.sum(elementwise)
    return xp.mean(elementwise)


def _frame_scalar(value: Array, mask: Array | None) -> Array:
    """Recover a frame scalar that was broadcast over the local atoms.

    The two norm regularisers are frame quantities, but the model can only emit
    per-atom variables, so each real atom carries the same value and padded ones
    are zeroed. Averaging over the real atoms returns the original scalar.
    """
    xp = array_api_compat.array_namespace(value)
    if value.ndim <= 1:
        return xp.reshape(value, ())
    if mask is None:
        return xp.mean(value)
    return masked_atom_mean(value, mask, ncomp=1)


def _token_mask_from_atoms(mask: Array, ncol: int) -> Array:
    """Mark the non-padding token columns: BOS, the real atoms, then EOS."""
    xp = array_api_compat.array_namespace(mask)
    n_real = xp.sum(xp.astype(mask, xp.int64), axis=-1)
    positions = xp.arange(ncol, dtype=xp.int64, device=array_api_compat.device(mask))[
        None, :
    ]
    return xp.astype(positions < (n_real + 2)[:, None], xp.int64)


def _clean_distances(coord_target: Array, mask: Array, ncol: int) -> Array:
    """Pairwise distances from the clean coordinates, virtual tokens included.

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
    diff = atoms[:, :, None, :] - tokens[:, None, :, :]
    return xp.sqrt(xp.sum(diff**2, axis=-1))


def _masked_nll(logits: Array, target: Array, pad_idx: int) -> Array:
    """Negative log likelihood over the selected positions.

    Upstream evaluates ``log_softmax`` in fp32 (``losses/unimol.py:36``) because
    it pretrains an fp16 model; the cast is kept so the value matches.
    """
    xp = array_api_compat.array_namespace(logits)
    logits = xp.astype(logits, xp.float32)
    x_max = xp.max(logits, axis=-1, keepdims=True)
    shifted = logits - x_max
    log_probs = shifted - xp.log(xp.sum(xp.exp(shifted), axis=-1, keepdims=True))
    target = xp.reshape(target, (-1,))
    keep = target != pad_idx
    picked = xp.take_along_axis(log_probs, xp.reshape(target, (-1, 1)), axis=1)
    picked = xp.reshape(picked, (-1,))
    picked = xp.where(keep, picked, xp.zeros_like(picked))
    count = xp.astype(xp.sum(xp.astype(keep, logits.dtype)), logits.dtype)
    # An empty selection contributes zero, as in the coordinate and distance terms.
    return -xp.sum(picked) / xp.where(count > 0, count, xp.ones_like(count))


@Loss.register("unimol")
class UniMolLoss(Loss):
    r"""Uni-Mol v1 self-supervised pretraining loss.

    .. math::

       L = w_t L_\text{token} + w_c L_\text{coord} + w_d L_\text{dist}
           + w_x L_{\|x\|} + w_p L_{\|\Delta p\|}

    Every term is a flat mean over the positions it covers, so molecules with
    more corrupted atoms weigh more, exactly as upstream.

    Parameters
    ----------
    masked_token_loss : float
        Weight of the element-prediction term.
    masked_coord_loss : float
        Weight of the coordinate-denoising term.
    masked_dist_loss : float
        Weight of the distance-prediction term.
    x_norm_loss : float
        Weight of the node-norm regulariser.
    delta_pair_repr_norm_loss : float
        Weight of the pair-delta-norm regulariser.
    beta : float
        Finite, nonnegative smooth L1 transition point for the coordinate
        and distance terms. Zero gives the absolute error.
    pad_idx : int
        Token id that marks padding, excluded from every term.
    """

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
        **kwargs: float,
    ) -> None:
        check_smooth_l1_beta(beta)
        self.masked_token_loss = masked_token_loss
        self.masked_coord_loss = masked_coord_loss
        self.masked_dist_loss = masked_dist_loss
        self.x_norm_loss = x_norm_loss
        self.delta_pair_repr_norm_loss = delta_pair_repr_norm_loss
        self.beta = beta
        self.pad_idx = pad_idx
        # The corruption settings live here because the objective owns them:
        # the labels are whatever the corruption produced.
        self.mask_prob = mask_prob
        self.leave_unmasked_prob = leave_unmasked_prob
        self.random_token_prob = random_token_prob
        self.noise_type = noise_type
        self.noise = noise
        self.data_seed = data_seed
        if not self.training_metric_names:
            raise ValueError(
                "UniMol training requires at least one positive loss weight."
            )

    @property
    def uses_all_heads(self) -> bool:
        """Whether all three prediction heads participate in the loss."""
        return (
            min(self.masked_token_loss, self.masked_coord_loss, self.masked_dist_loss)
            > 0
        )

    def call(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        """Evaluate the five terms and their weighted sum."""
        del learning_rate, natoms, mae
        mask = model_dict.get("mask")
        token_target = label_dict["unimol_token_target"]
        xp = array_api_compat.array_namespace(token_target)
        masked = token_target != self.pad_idx
        if mask is not None:
            masked = masked & xp.astype(mask, xp.bool, copy=False)
        more_loss = {}
        loss = None

        def add(term: Array, weight: float, name: str) -> None:
            nonlocal loss
            more_loss[name] = term
            loss = weight * term if loss is None else loss + weight * term

        if self.masked_token_loss > 0:
            # The model emits one row per local atom; the objective covers only
            # the corrupted ones, so they are gathered here.
            logits = model_dict["token_logits"]
            if logits.ndim == 3:
                logits = logits[masked]
            add(
                _masked_nll(logits, token_target[masked], self.pad_idx),
                self.masked_token_loss,
                "token_loss",
            )
        if self.masked_coord_loss > 0:
            coord_pred = model_dict["coord_update"][masked]
            coord_label = label_dict["unimol_coord_target"][masked]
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
            # Rows are the corrupted atoms; columns are every non-padding token,
            # BOS, EOS and the diagonal included (losses/unimol.py:159-180).
            ncol = model_dict["pair_dist"].shape[-1]
            token_mask = label_dict.get("unimol_token_mask")
            if token_mask is None:
                token_mask = _token_mask_from_atoms(mask, ncol)
            dist_target = label_dict.get("unimol_dist_target")
            if dist_target is None:
                dist_target = _clean_distances(
                    label_dict["unimol_coord_target"], mask, ncol
                )
            pair_mask = masked[..., None] & xp.astype(token_mask, xp.bool)[:, None, :]
            dist_label = (dist_target[pair_mask] - DIST_MEAN) / DIST_STD
            add(
                _mean_smooth_l1(
                    model_dict["pair_dist"][pair_mask], dist_label, self.beta
                ),
                self.masked_dist_loss,
                "dist_loss",
            )
        if self.x_norm_loss > 0:
            add(
                _frame_scalar(model_dict["x_norm"], mask),
                self.x_norm_loss,
                "x_norm_loss",
            )
        if self.delta_pair_repr_norm_loss > 0:
            add(
                _frame_scalar(model_dict["delta_pair_norm"], mask),
                self.delta_pair_repr_norm_loss,
                "delta_pair_norm_loss",
            )
        return loss, more_loss

    def frame_transform(
        self, type_map: list[str], stream: str = "default"
    ) -> "UniMolFrameTransform":
        """Build Uni-Mol's corruption, which also produces the labels.

        The stream identifies the task and split. The sampler identifies each
        visit independently of the decoder that processes the frame.
        """
        from deepmd.dpmodel.loss.unimol_transform import (
            UniMolFrameTransform,
        )

        return UniMolFrameTransform(
            type_map,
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
        return {
            name: Diagnostic("physical")
            for name, weight in (
                ("token_loss", self.masked_token_loss),
                ("coord_loss", self.masked_coord_loss),
                ("dist_loss", self.masked_dist_loss),
                ("x_norm_loss", self.x_norm_loss),
                ("delta_pair_norm_loss", self.delta_pair_repr_norm_loss),
            )
            if weight > 0
        }

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Labels produced by the Uni-Mol data transform, not by a simulation."""
        return [
            DataRequirementItem("unimol_token_target", ndof=1, atomic=True, must=True),
            DataRequirementItem("unimol_coord_target", ndof=3, atomic=True, must=True),
        ]

    def serialize(self) -> dict:
        """Serialize the loss module."""
        return {
            "@class": "UniMolLoss",
            "@version": 1,
            "masked_token_loss": self.masked_token_loss,
            "masked_coord_loss": self.masked_coord_loss,
            "masked_dist_loss": self.masked_dist_loss,
            "x_norm_loss": self.x_norm_loss,
            "delta_pair_repr_norm_loss": self.delta_pair_repr_norm_loss,
            "beta": self.beta,
            "pad_idx": self.pad_idx,
            "mask_prob": self.mask_prob,
            "leave_unmasked_prob": self.leave_unmasked_prob,
            "random_token_prob": self.random_token_prob,
            "noise_type": self.noise_type,
            "noise": self.noise,
            "data_seed": self.data_seed,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "UniMolLoss":
        """Deserialize the loss module."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        return cls(**data)
