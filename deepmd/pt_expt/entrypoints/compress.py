# SPDX-License-Identifier: LGPL-3.0-or-later
"""Command-line model compression for PT-expt."""

from pathlib import (
    Path,
)

from deepmd.pt_expt.export.compress import (
    compress_file,
)
from deepmd.utils.bibliography import (
    log_citations,
)


def _archive_path(path: str) -> str:
    suffix = Path(path).suffix
    if not suffix:
        return f"{path}.pte"
    if suffix in (".pte", ".pt2"):
        return path
    raise ValueError(
        f"dp --pt-expt compress requires .pte or .pt2 files, got {path!r}. "
        "To compress a training checkpoint, use "
        "dp --pt-expt freeze --compress -c MODEL.pt."
    )


def enable_compression(
    input_file: str,
    output: str,
    stride: float = 0.01,
    extrapolate: int = 5,
    check_frequency: int = -1,
    training_script: str | None = None,
    recompute_min_nbor_dist: bool = False,
    *,
    fitting_precision: str = "auto",
) -> None:
    """Compress a .pte or .pt2 model by tabulating embedding nets.

    Parameters
    ----------
    input_file : str
        Path to the input .pte or .pt2 model file.
    output : str
        Path to the output compressed .pte or .pt2 model file.
    stride : float
        The uniform stride of the first table.
    extrapolate : int
        The scale of model extrapolation.
    check_frequency : int
        The overflow check frequency.
    training_script : str or None
        Path to training script, used to compute min_nbor_dist if not
        stored in the model.
    recompute_min_nbor_dist : bool
        Ignore the min_nbor_dist stored in the model and recompute it from
        the training data. Requires training_script. Only applies to models
        whose compression consumes the statistic; it is ignored, with a
        warning, for a model that tabulates over an analytically bounded
        domain.
    fitting_precision : str, optional
        Fitting arithmetic for compressed DPA4C exports, as in
        :func:`deepmd.pt_expt.export.serialization.deserialize_to_file`.
    """
    keys = compress_file(
        input_file=_archive_path(input_file),
        output=_archive_path(output),
        stride=stride,
        extrapolate=extrapolate,
        check_frequency=check_frequency,
        training_script=training_script,
        recompute_min_nbor_dist=recompute_min_nbor_dist,
        fitting_precision=fitting_precision,
    )
    log_citations(keys)
