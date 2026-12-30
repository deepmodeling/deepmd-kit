# SPDX-License-Identifier: LGPL-3.0-or-later
"""Write model features in system, frame and atom order."""

from __future__ import (
    annotations,
)

import logging
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    TypeVar,
)

import h5py
import numpy as np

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

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )

    from deepmd.infer import (
        DeepEval,
    )

_Features = TypeVar("_Features")

log = logging.getLogger(__name__)


def write_descriptors(
    model: DeepEval,
    *,
    systems: Sequence[str],
    output: str,
    dtype: str,
) -> None:
    """Save one NumPy array per system in the output directory.

    Each array has shape (nframes, natoms, descriptor_dim). Repeated system
    names receive consecutive suffixes, starting at ``_1``.
    """
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    for name, path in _feature_systems(systems).items():
        target = directory / f"{name}.npy"
        np.save(target, _descriptors(model, path, dtype))
        log.info("Saved descriptors for %s to %s", path, target)


def write_embeddings(
    model: DeepEval,
    *,
    systems: Sequence[str],
    output: str,
    dtype: str,
) -> None:
    """Save model features in one HDF5 group per system.

    The file records the model type map. Each group stores its source path
    and frame count as attributes. The datasets contain per-atom descriptors,
    the inputs to the last fitting projection, their masked sum per frame,
    and the atom types in model order.
    """
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(target, "w") as h5file:
        h5file.attrs["type_map"] = np.array(
            model.get_type_map(), dtype=h5py.string_dtype()
        )
        for name, path in _feature_systems(systems).items():
            group = h5file.create_group(name)
            group.attrs["system"] = path
            _write_embeddings(group, model, path, dtype)
            log.info("Saved %d frames to group %s", group.attrs["nframes"], name)
    log.info("Embeddings saved to %s", target)


def _feature_systems(paths: Sequence[str]) -> dict[str, str]:
    """Assign a unique output name to each system in input order."""
    systems = {}
    for path in paths:
        base = Path(path).name or "system"
        name = base
        index = 1
        while name in systems:
            name = f"{base}_{index}"
            index += 1
        systems[name] = path
    return systems


def _feature_batches(
    model: DeepEval,
    path: str,
    evaluate: Callable[..., _Features],
    dtype: str,
) -> Iterator[tuple[int, np.ndarray, _Features]]:
    """Yield the frame count, batch atom types and requested features."""
    data = DeepmdData(
        path, shuffle_test=False, type_map=model.get_type_map(), sort_atoms=False
    )
    conditions = model_conditions(model)
    add_model_conditions(data, conditions)
    for batch in data.iter_test(chunk_atoms=test_chunk_atoms()):
        yield (
            data.nframes,
            batch["type"],
            evaluate_batch(evaluate, data, batch, conditions=conditions, dtype=dtype),
        )


def _descriptors(model: DeepEval, path: str, dtype: str) -> np.ndarray:
    """Assemble batches in frame order, reusing a single complete result."""
    start = 0
    for total, _, values in _feature_batches(model, path, model.eval_descriptor, dtype):
        if len(values) == total:
            return values
        if start == 0:
            descriptors = np.empty((total, *values.shape[1:]), dtype=values.dtype)
        descriptors[start : start + len(values)] = values
        start += len(values)
    if start == 0:
        raise RuntimeError(f"No frames to evaluate in {path}")
    return descriptors


def _write_embeddings(
    group: h5py.Group, model: DeepEval, path: str, dtype: str
) -> None:
    """Write each batch directly into its slice of the system datasets."""
    datasets: dict[str, h5py.Dataset] = {}
    start = 0
    for total, types, features in _feature_batches(
        model, path, model.eval_embedding, dtype
    ):
        nframes = len(types)
        descriptor, atomic, structural = features
        for key, values in (
            ("descriptor", descriptor),
            ("atomic_feature", atomic),
            ("structural_feature", structural),
            ("atom_types", np.asarray(types, dtype=np.int32)),
        ):
            if start == 0:
                datasets[key] = group.create_dataset(
                    key,
                    shape=(total, *values.shape[1:]),
                    dtype=values.dtype,
                    compression="gzip",
                    compression_opts=9,
                    shuffle=True,
                )
            datasets[key][start : start + nframes] = values
        del features, descriptor, atomic, structural
        start += nframes
    group.attrs["nframes"] = start
