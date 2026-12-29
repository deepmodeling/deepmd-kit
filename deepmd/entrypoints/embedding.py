# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate model embeddings using a trained DeePMD-kit model."""

import logging
from collections.abc import (
    Callable,
    Iterator,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
    TypeVar,
)

import h5py
import numpy as np

from deepmd.data.paths import (
    expand_sys_str,
)
from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.data.sampling import (
    test_chunk_atoms,
)
from deepmd.infer.deep_eval import (
    DeepEval,
)
from deepmd.infer.inputs import (
    add_model_conditions,
    evaluate_batch,
)

__all__ = ["embedding"]

_Features = TypeVar("_Features")

log = logging.getLogger(__name__)

# Byte shuffle plus gzip gives a strong compression ratio on floating-point
# embeddings without any optional HDF5 plugin: shuffle groups the equal-order
# bytes of neighboring values so the deflate stage finds longer runs.
_HDF5_DATASET_KWARGS = {
    "compression": "gzip",
    "compression_opts": 9,
    "shuffle": True,
}


def feature_systems(system: str, datafile: str | None) -> dict[str, str]:
    """Assign a unique output name to each system in input order."""
    if datafile is None:
        paths = expand_sys_str(system)
    else:
        with open(datafile) as datalist:
            paths = [line.strip() for line in datalist if line.strip()]
    if not paths:
        raise RuntimeError("Did not find valid system")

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


def feature_batches(
    dp: DeepEval,
    system_path: str,
    evaluate: Callable[..., _Features],
    dtype: str,
) -> Iterator[tuple[int, np.ndarray, _Features]]:
    """Yield system frame count, batch atom types and features in input order."""
    data = DeepmdData(
        system_path,
        shuffle_test=False,
        type_map=dp.get_type_map(),
        sort_atoms=False,
    )
    add_model_conditions(dp, data)
    for batch in data.iter_test(chunk_atoms=test_chunk_atoms()):
        yield (
            data.nframes,
            batch["type"],
            evaluate_batch(dp, data, batch, evaluate, dtype=dtype),
        )


def _write_embeddings(
    group: h5py.Group, dp: DeepEval, system_path: str, dtype: str
) -> None:
    """Write contiguous frame batches with uniform input availability."""
    datasets: dict[str, h5py.Dataset] = {}
    start = 0
    for total, types, features in feature_batches(
        dp, system_path, dp.eval_embedding, dtype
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
                    **_HDF5_DATASET_KWARGS,
                )
            datasets[key][start : start + nframes] = values
        del features, descriptor, atomic, structural
        start += nframes
    group.attrs["nframes"] = start


def embedding(
    *,
    model: str,
    system: str,
    datafile: str | None,
    output: str = "embedding.hdf5",
    head: str | None = None,
    dtype: str = "fp32",
    **kwargs: Any,
) -> None:
    """Evaluate embeddings for the given systems and store them in one HDF5 file.

    Three embeddings are produced per system in a single forward pass: the
    per-atom ``descriptor``, the per-atom ``atomic_feature`` (the activation
    after the last fitting hidden layer), and the per-structure
    ``structural_feature`` (the masked atom-sum of ``atomic_feature``).

    Parameters
    ----------
    model : str
        Path where the model is stored.
    system : str
        System directory; systems are detected recursively.
    datafile : str, optional
        Path to a file listing system directories, one per line.
    output : str
        Output HDF5 file. Each system becomes a group holding the three
        embedding datasets.
    head : str, optional
        (Supported backend: PyTorch, PyTorch Exportable) Task head if in
        multi-task mode.
    dtype : str
        Output dtype for embedding arrays: ``"fp32"``, ``"fp64"``, or
        ``"native"``.
    **kwargs
        Additional arguments.

    Notes
    -----
    Each system supplies the inputs the model conditions on, read as
    ``dp test`` reads them: the frame parameters (``fparam``), the atomic
    parameters (``aparam``), and the charge and spin multiplicity
    (``charge_spin``). An optional one that the system does not carry falls
    back to the default of the model.

    The output HDF5 file stores one group per system. The group name is the
    system directory's base name (de-duplicated on collision), and the source
    directory is recorded in the group's ``system`` attribute. Each group holds
    the datasets ``descriptor`` (nframes, natoms, dim_descriptor),
    ``atomic_feature`` (nframes, natoms, dim_hidden),
    ``structural_feature`` (nframes, dim_hidden), and ``atom_types``
    (nframes, natoms), together with an ``nframes`` attribute; the frame axis
    follows the system's frame order. The model ``type_map`` is stored as a
    file-level attribute. The three embedding datasets are stored using the
    selected ``dtype``, and all datasets use gzip + shuffle compression.

    Raises
    ------
    RuntimeError
        If no valid system was found.
    """
    systems = feature_systems(system, datafile)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with DeepEval(model, head=head) as dp, h5py.File(output_path, "w") as h5file:
        h5file.attrs["type_map"] = np.array(
            dp.get_type_map(), dtype=h5py.string_dtype()
        )
        for name, path in systems.items():
            log.info("Evaluating embeddings for %s", path)
            group = h5file.create_group(name)
            group.attrs["system"] = path
            _write_embeddings(group, dp, path, dtype)
            log.info("Stored group '%s' with %d frames", name, group.attrs["nframes"])

    log.info("Embeddings saved to %s", output_path)
