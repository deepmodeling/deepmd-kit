# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate descriptors using trained DeePMD model."""

import logging
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.entrypoints.embedding import (
    feature_batches,
    feature_systems,
)
from deepmd.infer.deep_eval import (
    DeepEval,
)

__all__ = ["eval_desc"]

log = logging.getLogger(__name__)


def eval_desc(
    *,
    model: str,
    system: str,
    datafile: str | None,
    output: str = "desc",
    head: str | None = None,
    dtype: str = "native",
    **kwargs: Any,
) -> None:
    """Evaluate descriptors for given systems.

    Parameters
    ----------
    model : str
        path where model is stored
    system : str
        system directory
    datafile : str, optional
        the path to the list of systems to process
    output : str
        output directory for descriptor files
    head : str, optional
        (Supported backend: PyTorch) Task head if in multi-task mode.
    dtype : str
        Output dtype for descriptor arrays: ``"fp32"``, ``"fp64"``, or
        ``"native"``.
    **kwargs
        additional arguments

    Notes
    -----
    Descriptors are saved as 3D numpy arrays with shape (nframes, natoms, ndesc)
    in the original frame and atom order. Each frame uses its supplied model
    conditions or the model defaults. Systems with the same base name receive
    consecutive suffixes such as ``_1`` and ``_2`` after the first occurrence.

    Raises
    ------
    RuntimeError
        if no valid system was found
    """
    systems = feature_systems(system, datafile)
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with DeepEval(model, head=head) as dp:
        for name, path in systems.items():
            log.info("Evaluating descriptors for %s", path)
            desc_file = output_dir / f"{name}.npy"
            np.save(desc_file, _descriptors(dp, path, dtype))
            log.info("Saved descriptors to %s", desc_file)


def _descriptors(dp: DeepEval, system_path: str, dtype: str) -> np.ndarray:
    """Assemble batches in frame order, reusing a single complete result."""
    start = 0
    for total, _, values in feature_batches(dp, system_path, dp.eval_descriptor, dtype):
        if len(values) == total:
            return values
        if start == 0:
            descriptors = np.empty((total, *values.shape[1:]), dtype=values.dtype)
        descriptors[start : start + len(values)] = values
        start += len(values)
    if start == 0:
        raise RuntimeError(f"No frames to evaluate in {system_path}")
    return descriptors
