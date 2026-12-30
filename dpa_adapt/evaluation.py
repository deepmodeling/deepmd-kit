# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-level predictions and metrics for adapted DeePMD models."""

import glob
from pathlib import (
    Path,
)

import numpy as np

from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.utils.dotdict import (
    DotDict,
)


def latest_checkpoint(output_dir: str) -> tuple[Path | None, int]:
    """Return the latest numbered checkpoint and its training step."""
    from deepmd.train.storage import (
        CheckpointStore,
    )

    store = CheckpointStore(Path(output_dir) / "model.ckpt")
    candidates = (
        (path, step)
        for path in store.directory.glob(f"{store.prefix.name}-*{store.suffix}")
        if (step := store.step_of(path)) is not None and path.is_file()
    )
    return max(candidates, key=lambda entry: entry[1], default=(None, 0))


def training_checkpoint(output_dir: str) -> str:
    checkpoint, _ = latest_checkpoint(output_dir)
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
    from deepmd.data.reader import (
        DeepmdData,
    )
    from deepmd.data.sampling import (
        test_chunk_atoms,
    )
    from deepmd.evaluation.metrics import (
        compute_error_stat,
    )
    from deepmd.infer import (
        DeepEval,
        DeepPot,
    )
    from deepmd.infer.deep_property import (
        DeepProperty,
    )
    from deepmd.infer.inputs import (
        add_model_conditions,
        evaluate_batch,
    )

    predictions = []
    labels = []
    with DeepEval(checkpoint, head=head) as model:
        if isinstance(model, DeepProperty):
            label, width = model.get_var_name(), model.task_dim
        elif isinstance(model, DeepPot):
            label, width = "energy", 1
        else:
            raise ValueError("Adaptation requires a property or energy model.")

        for system in systems:
            data = DeepmdData(
                system,
                set_prefix="set",
                shuffle_test=False,
                type_map=model.get_type_map(),
                sort_atoms=False,
            )
            add_model_conditions(model, data)
            data.add(label, width, atomic=False, must=True, high_prec=True)
            for batch in data.iter_test(chunk_atoms=test_chunk_atoms()):
                prediction = evaluate_batch(model, data, batch)[0]
                predictions.append(prediction.reshape(-1, width))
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
