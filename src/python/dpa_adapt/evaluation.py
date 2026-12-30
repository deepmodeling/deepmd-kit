# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-level predictions and metrics for adapted DeePMD models."""

from __future__ import (
    annotations,
)

import glob
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from dpa_adapt.data.errors import (
    DPADataError,
)

if TYPE_CHECKING:
    from deepmd.train.progress.storage import (
        CheckpointStore,
    )


class DotDict(dict):
    """A dict subclass that allows attribute-style access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'DotDict' has no attribute '{name}'") from None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError:
            raise AttributeError(f"'DotDict' has no attribute '{name}'") from None


def checkpoint_store(output_dir: str) -> CheckpointStore:
    """Locate the checkpoint family shared by single-task and joint training."""
    from deepmd.train.progress.storage import (
        CheckpointStore,
    )

    return CheckpointStore(Path(output_dir) / "model.ckpt")


def training_checkpoint(output_dir: str) -> str:
    checkpoint, _ = checkpoint_store(output_dir).latest()
    if checkpoint is None:
        raise RuntimeError(f"No checkpoint found in {output_dir}. Call fit() first.")
    return str(checkpoint)


def expand_systems(spec: str | list[str], label: str) -> list[str]:
    """Expand each pattern in order and evaluate each system only once."""
    patterns = [spec] if isinstance(spec, str) else spec
    systems = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise ValueError(f"{label} pattern {pattern!r} resolved to 0 systems.")
        systems.extend(matches)
    if not systems:
        raise ValueError(f"{label} resolved to 0 systems.")
    return list(dict.fromkeys(systems))


def evaluate_checkpoint(
    checkpoint: str,
    systems: list[str],
    head: str | None = None,
) -> DotDict:
    """Evaluate all frames in input order using the selected task's label and width."""
    from deepmd.data.array.reader import (
        DeepmdData,
    )
    from deepmd.data.sampling import (
        test_chunk_atoms,
    )
    from deepmd.evaluation.inputs import (
        add_model_conditions,
        evaluate_batch,
        model_conditions,
    )
    from deepmd.evaluation.metrics import (
        compute_error_stat,
    )
    from deepmd.infer import (
        DeepEval,
    )

    predictions = []
    labels = []
    with DeepEval(checkpoint, head=head) as model:
        if model.output_kind not in ("property", "ener"):
            raise ValueError("Adaptation requires a property or energy model.")
        field = model.output_def.def_outp.readout()
        if field is None:
            raise ValueError("Adaptation requires a frame-level prediction.")
        label, width = field.name, field.size
        conditions = model_conditions(model)
        for system in systems:
            data = DeepmdData(
                system,
                set_prefix="set",
                shuffle_test=False,
                type_map=model.get_type_map(),
                sort_atoms=False,
            )
            add_model_conditions(data, conditions)
            data.add(label, width, atomic=False, must=True, high_prec=True)
            for batch in data.iter_test(chunk_atoms=test_chunk_atoms()):
                prediction = evaluate_batch(
                    model.predict,
                    data,
                    batch,
                    conditions=conditions,
                    output=label,
                )
                predictions.append(prediction[label].reshape(-1, width))
                labels.append(batch[label].reshape(-1, width))

    predicted = np.concatenate(predictions)
    reference = np.concatenate(labels)
    errors = compute_error_stat(predicted, reference)
    return DotDict(
        {
            "predictions": predicted,
            "labels": reference,
            "mae": errors.mae,
            "rmse": errors.rmse,
            "n_frames": len(reference),
            "n_systems": len(systems),
        }
    )


def r2_score(predicted: np.ndarray, reference: np.ndarray) -> float:
    """Return the fraction of variance explained across all supplied values."""
    residual = np.sum((predicted - reference) ** 2)
    total = np.sum((reference - reference.mean()) ** 2)
    return float(1.0 - residual / total) if total > 0 else float("nan")


def evaluate_regressor(
    predictions: np.ndarray, labels: np.ndarray, target_key: str | list[str]
) -> DotDict:
    """Score named properties separately or one vector-valued target jointly."""
    from deepmd.evaluation.metrics import (
        compute_error_stat,
    )

    labels = labels.reshape(len(labels), -1)
    if predictions.shape != labels.shape:
        raise DPADataError(
            f"Shape mismatch: predictions {predictions.shape} vs labels {labels.shape}."
        )
    result = DotDict(predictions=predictions, labels=labels)
    if isinstance(target_key, list):
        result.update(mae={}, rmse={}, r2={})
        for key, pred, ref in zip(target_key, predictions.T, labels.T, strict=True):
            errors = compute_error_stat(pred, ref)
            result.mae[key] = errors.mae
            result.rmse[key] = errors.rmse
            result.r2[key] = r2_score(pred, ref)
    else:
        errors = compute_error_stat(predictions, labels)
        result.update(
            mae=errors.mae, rmse=errors.rmse, r2=r2_score(predictions, labels)
        )
    return result
