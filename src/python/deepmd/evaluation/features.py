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
)

import h5py
import numpy as np

from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.evaluation.dataset import (
    staged_results,
)
from deepmd.evaluation.inputs import (
    evaluate_batch,
    evaluation_batches,
    model_conditions,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Sequence,
    )

    from deepmd.files import (
        InputFile,
    )
    from deepmd.infer import (
        DeepEval,
    )

log = logging.getLogger(__name__)


def write_descriptors(
    model: DeepEval,
    *,
    systems: Sequence[str],
    output: str,
    dtype: str,
    datafile: str | None = None,
) -> None:
    """Save one NumPy array per system in the output directory.

    Each array has shape (nframes, natoms, descriptor_dim). Repeated system
    names receive consecutive suffixes, starting at ``_1``.
    """
    targets = descriptor_files(systems, output)
    inputs = _feature_inputs(model, systems, datafile)
    with staged_results(Path(output), inputs, targets, systems=systems) as directory:
        for target, path in targets.items():
            _write_descriptors(directory / target.name, model, path, dtype)
    for target, path in targets.items():
        log.info("Saved descriptors for %s to %s", path, target)


def write_embeddings(
    model: DeepEval,
    *,
    systems: Sequence[str],
    output: str,
    dtype: str,
    datafile: str | None = None,
) -> None:
    """Save model features in one HDF5 group per system.

    The file records the model type map. Each group stores its source path
    and frame count as attributes. The datasets contain per-atom descriptors,
    the inputs to the last fitting projection, their masked sum per frame,
    and the atom types in model order.
    """
    target = Path(output)
    inputs = _feature_inputs(model, systems, datafile)
    with (
        staged_results(target.parent, inputs, [target], systems=systems) as directory,
        h5py.File(directory / target.name, "w") as h5file,
    ):
        h5file.attrs["type_map"] = np.array(
            model.get_type_map(), dtype=h5py.string_dtype()
        )
        for name, path in _feature_systems(systems).items():
            group = h5file.create_group(name)
            group.attrs["system"] = path
            _write_embeddings(group, model, path, dtype)
            log.info("Computed %d frames for group %s", group.attrs["nframes"], name)
    log.info("Embeddings saved to %s", target)


def _feature_inputs(
    model: DeepEval,
    systems: Sequence[str],
    datafile: str | None,
) -> Iterable[str | InputFile]:
    """Identify every source that the feature files must preserve."""
    if model.has_spin:
        raise NotImplementedError(
            "Feature extraction is not supported for spin models."
        )
    if not systems:
        raise ValueError("At least one system is required for feature extraction.")
    return (p for p in (model.session.source_file, datafile) if p is not None)


def descriptor_files(systems: Sequence[str], output: str) -> dict[Path, str]:
    """Map each descriptor output to its input system in discovery order."""
    directory = Path(output)
    return {
        directory / f"{name}.npy": path
        for name, path in _feature_systems(systems).items()
    }


def _feature_systems(paths: Sequence[str]) -> dict[str, str]:
    """Give repeated source names distinct output names."""
    systems = {}
    next_suffix: dict[str, int] = {}
    for path in paths:
        base = Path(path).name or "system"
        name = base
        index = next_suffix.get(base, 1)
        while name in systems:
            name = f"{base}_{index}"
            index += 1
        next_suffix[base] = index
        systems[name] = path
    return systems


def _feature_batches[Features](
    model: DeepEval,
    path: str,
    evaluate: Callable[..., Features],
    dtype: str,
) -> Iterator[tuple[int, np.ndarray, Features]]:
    """Yield the frame count, batch atom types and requested features."""
    data = DeepmdData(
        path, shuffle_test=False, type_map=model.get_type_map(), sort_atoms=False
    )
    conditions = model_conditions(model)
    data.add_data_requirements(list(conditions))
    for batch in evaluation_batches(
        data, uniform_charge_spin=model.requires_uniform_charge_spin
    ):
        yield (
            data.nframes,
            batch["type"],
            evaluate_batch(evaluate, data, batch, conditions=conditions, dtype=dtype),
        )


def _write_descriptors(target: Path, model: DeepEval, path: str, dtype: str) -> None:
    """Write C-order frames in one pass without assembling the full trajectory."""
    written = 0
    with target.open("wb") as stream:
        for total, _, values in _feature_batches(
            model, path, model.eval_descriptor, dtype
        ):
            if written == 0:
                shape = values.shape[1:]
                precision = values.dtype
                header = {
                    "descr": np.lib.format.dtype_to_descr(precision),
                    "fortran_order": False,
                    "shape": (total, *shape),
                }
                np.lib.format.write_array_header_1_0(stream, header)
            elif values.shape[1:] != shape or values.dtype != precision:
                raise ValueError(f"Inconsistent descriptor columns in {path!r}.")
            values.tofile(stream)
            written += len(values)
            del values
        if written != total:
            raise ValueError(
                f"Expected {total} descriptor frames in {path!r}, got {written}."
            )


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
