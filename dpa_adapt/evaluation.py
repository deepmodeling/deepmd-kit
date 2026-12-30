# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-level predictions and metrics for adapted DeePMD models."""

import glob
from pathlib import (
    Path,
)

import numpy as np

from dpa_adapt.utils.dotdict import (
    DotDict,
)


def latest_checkpoint(output_dir: str) -> tuple[Path | None, int]:
    """Return the latest numbered checkpoint and its training step."""
    from deepmd.dpmodel.train.checkpoint import (
        CheckpointStore,
    )

    store = CheckpointStore(Path(output_dir) / "model.ckpt")
    steps = (
        step
        for path in store.directory.glob("model.ckpt-*.pt")
        if (step := store.step_of(path)) is not None
    )
    step = max(steps, default=None)
    return (None, 0) if step is None else (store.path_for(step), step)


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
